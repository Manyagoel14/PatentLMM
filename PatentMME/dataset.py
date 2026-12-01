from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, dataloader
from torch.nn.utils.rnn import pad_sequence
from transformers import LayoutLMv3ImageProcessor


def image_id_aliases(path_or_name):
    """Filenames in splits often include .png; JSON keys often do not (and vice versa)."""
    raw = str(path_or_name).replace("\\", "/").rstrip("/")
    name = Path(raw).name
    stem = Path(name).stem
    aliases = {raw, name, stem}
    suffix = Path(name).suffix.lower()
    if suffix:
        aliases.add(stem + suffix)
        aliases.add(stem + suffix.upper())
    else:
        aliases.add(stem + ".png")
    return aliases


def alias_annotation_keys(mapping):
    """Index each record by original key, basename, stem, and stem.png."""
    if not mapping:
        return mapping
    aliased = dict(mapping)
    for key, value in mapping.items():
        if str(key).startswith("_"):
            continue
        for alias in image_id_aliases(key):
            aliased.setdefault(alias, value)
    return aliased


def lookup_annotation(mapping, im_name):
    for alias in image_id_aliases(im_name):
        if alias in mapping:
            return mapping[alias]
    raise KeyError(im_name)


def has_annotation(mapping, path_or_name):
    return any(alias in mapping for alias in image_id_aliases(path_or_name))


def custom_collate(batch):
    images = [b.pop('image') for b in batch]
    ocr_input_ids = [b.pop('ocr_input_ids') for b in batch]
    ocr_attention_mask = [b.pop('ocr_attention_mask') for b in batch]
    ocr_bboxes = [b.pop('ocr_bboxes') for b in batch]
    # block_ids = [b.pop('block_ids') for b in batch]
    # block_bboxes = [b.pop('block_bboxes') for b in batch]
    pch_labels = torch.stack([b.pop('pch_labels') for b in batch], dim=0)
    
    tna_labels = [b.pop('tna_labels') for b in batch]

    tna_nodeid_patch_map = torch.stack([b.pop('tna_nodeid_patch_map') for b in batch])
    
    ocr_input_ids = pad_sequence(ocr_input_ids, batch_first=True, padding_value=1)
    ocr_attention_mask = pad_sequence(ocr_attention_mask, batch_first=True, padding_value=0)
    ocr_bboxes = pad_sequence(ocr_bboxes, batch_first=True, padding_value=0)
    tna_labels = pad_sequence(tna_labels, batch_first=True, padding_value=-100)

    n_nodes = tna_nodeid_patch_map.shape[1]
    valid_tna = tna_labels[tna_labels >= 0]
    if valid_tna.numel() == 0:
        max_tna_node = 1
    else:
        max_tna_node = min(int(valid_tna.max().item()) + 1, n_nodes)
    
    tna_labels[tna_labels > max_tna_node - 1] = -100

    tna_nodeid_patch_map = tna_nodeid_patch_map[:, :max_tna_node, :]

    # image_names = [b.pop('im_name') for b in batch]
    
    collated_batch = dataloader.default_collate(batch)

    collated_batch['images'] = images
    collated_batch['ocr_input_ids'] = ocr_input_ids
    collated_batch['ocr_attention_mask'] = ocr_attention_mask
    collated_batch['ocr_bboxes'] = ocr_bboxes
    # collated_batch['block_ids'] = block_ids
    # collated_batch['block_bboxes'] = block_bboxes
    collated_batch['pch_labels'] = pch_labels
    collated_batch['tna_labels'] = tna_labels
    collated_batch['tna_nodeid_patch_map'] = tna_nodeid_patch_map
    # collated_batch['image_names'] = image_names

    return collated_batch


def _normalize_nodeid_patch_map(raw):
    """generate_patentmme_anns.py writes a list of patch-id lists (one per node)."""
    if isinstance(raw, list):
        return {str(i): patches for i, patches in enumerate(raw)}
    if isinstance(raw, dict):
        return raw
    raise TypeError(f"Unexpected tna_nodeid_patch_map type: {type(raw)}")


def _unwrap_seq(value):
    """Drop the extra batch-of-1 dim used in LayoutLM OCR JSON (and some TNA dumps)."""
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        return value[0]
    return value

class Collator:
    def __init__(self, image_size):
        self.processor = LayoutLMv3ImageProcessor.from_pretrained("microsoft/layoutlmv3-large", apply_ocr=False)
        self.processor.size = {"height": image_size, "width": image_size}

    def __call__(self, batch):
        out = custom_collate(batch)
        out["pixel_values"] = self.processor(out.pop("images"), return_tensors="pt")["pixel_values"]
        return out

class HUPDdataset(Dataset):
    def __init__(self, ims_paths, ocr_data, block_annotations, pch_annotations, tna_annotations,
                 tna_nodeid_patch_map, image_size, patch_size, n_classes_frcnn, n_nodes, split='train',
                 images_dir=None):
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.n_classes_frcnn = int(n_classes_frcnn)
        self.n_nodes = int(n_nodes)
        self.n_patches = (self.image_size // self.patch_size) ** 2
        self.images_dir = Path(images_dir) if images_dir else None

        self.ims_paths = ims_paths
        # if ds_size != -1:
        #     self.ims_paths = self.ims_paths[:ds_size]
        self.ocr = ocr_data
        self.block_annotations = block_annotations
        self.pch_annotations = pch_annotations
        self.tna_annotations = tna_annotations
        self.tna_nodeid_patch_map = tna_nodeid_patch_map

    def __len__(self):
        return len(self.ims_paths)

    def _resolve_image_path(self, im_pth, im_name):
        stem = Path(im_name).stem
        candidates = []
        search_dirs = []
        if self.images_dir is not None:
            search_dirs.append(self.images_dir)
        search_dirs.append(Path(im_pth).parent)
        names = [im_name, f"{stem}.png", stem]
        for directory in search_dirs:
            for name in names:
                candidates.append(directory / name)
        candidates.append(Path(im_pth))
        seen = set()
        for candidate in candidates:
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if candidate.is_file():
                return candidate
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(f"Could not find image {im_name}. Tried: {tried}")

    def __getitem__(self, idx):
        try:
            im_pth = self.ims_paths[idx]
            im_name = Path(im_pth).name
            # im_pth = self.ims_paths[idx] + '.png'
            # im_name = im_pth

            image = Image.open(self._resolve_image_path(im_pth, im_name)).convert("RGB")
            # image = Image.open(os.path.join('/storage/PatentQA/gen_data/DATASET/images_combined/', f'{im_name}')).convert('RGB')

            im_pch_ann = lookup_annotation(self.pch_annotations, im_name)

            im_tna_ann = lookup_annotation(self.tna_annotations, im_name)
            im_tna_nodeid_patch_map = _normalize_nodeid_patch_map(
                lookup_annotation(self.tna_nodeid_patch_map, im_name)
            )
            
            pch_labels = torch.zeros(self.n_patches, self.n_classes_frcnn)
            for cls, ls_patches in im_pch_ann.items():
                cid = int(cls)
                if cid < 0 or cid >= self.n_classes_frcnn:
                    continue
                patch_idx = [p - 1 for p in ls_patches if 1 <= int(p) <= self.n_patches]
                if patch_idx:
                    pch_labels[patch_idx, cid] = 1

            ocr_entry = lookup_annotation(self.ocr, im_name)
            ocr_input_ids = _unwrap_seq(ocr_entry['input_ids'])
            ocr_attention_mask = _unwrap_seq(ocr_entry['attention_mask'])
            ocr_bboxes = _unwrap_seq(ocr_entry['bbox'])
            tna_labels = _unwrap_seq(im_tna_ann)

            # +1 for nodes beyond n_nodes
            # tna_labels = [-100]*len(im_tna_ann)
            # for word_id, word_node in enumerate(im_tna_ann):
            #     if word_node == -100:
            #         tna_labels[word_id] = self.n_nodes
            #     elif word_node >= self.n_nodes:
            #         tna_labels[word_id] = self.n_nodes
            #     else:
            #         tna_labels[word_id] = word_node
            # tna_labels[0] = -100        # CLS token
            # tna_labels[-1] = -100       # SEP token

            n_tokens = len(ocr_input_ids)
            if len(tna_labels) < n_tokens:
                tna_labels = list(tna_labels) + [-100] * (n_tokens - len(tna_labels))
            elif len(tna_labels) > n_tokens:
                tna_labels = list(tna_labels)[:n_tokens]
            
            if n_tokens > 512:
                ocr_input_ids = ocr_input_ids[:511] + [ocr_input_ids[-1]]
                ocr_attention_mask = ocr_attention_mask[:511] + [ocr_attention_mask[-1]]
                ocr_bboxes = ocr_bboxes[:511] + [ocr_bboxes[-1]]
                tna_labels = tna_labels[:511] + [tna_labels[-1]]
            
            tna_nodeid_patch_map_tensor = torch.zeros(self.n_nodes, self.n_patches)
            for node, patches in im_tna_nodeid_patch_map.items():
                node_idx = int(node)
                if node_idx < 0 or node_idx >= self.n_nodes or not patches:
                    continue
                patch_idx = [int(p) - 1 for p in patches if 1 <= int(p) <= self.n_patches]
                if patch_idx:
                    tna_nodeid_patch_map_tensor[node_idx, patch_idx] = 1
            
            # if torch.count_nonzero(tna_nodeid_patch_map_tensor.sum(-1, keepdim=True)) != self.n_nodes:
            #     print('image_name:', im_name)
            #     print('node_patch_mapping:', tna_nodeid_patch_map_tensor)
                
            sample = {
                'image': image,
                'ocr_input_ids': torch.tensor(ocr_input_ids),
                'ocr_attention_mask': torch.tensor(ocr_attention_mask),
                'ocr_bboxes': torch.tensor(ocr_bboxes),
                'pch_labels': pch_labels,
                'tna_labels': torch.tensor(tna_labels),
                'tna_nodeid_patch_map': tna_nodeid_patch_map_tensor,
                'im_name': im_name
            }

            return sample
        except Exception as e:
            print(f"Error loading index {idx}: {e}")
            raise
