# from torch.utils.data import Dataset, dataloader
# import torchvision.transforms as transforms
# import os
# from PIL import Image
# import json
# import torch
# from torch.nn.utils.rnn import pad_sequence

# def custom_collate(batch):
#     desc = [b.pop('description') for b in batch]
#     ocr_input_ids = [b.pop('ocr_input_ids') for b in batch]
#     ocr_attention_mask = [b.pop('ocr_attention_mask') for b in batch]
#     ocr_bboxes = [b.pop('ocr_bboxes') for b in batch]
#     fig_id = [b.pop('fig_id') for b in batch]
#     img = [b.pop('img') for b in batch]

#     ocr_input_ids = pad_sequence(ocr_input_ids, batch_first=True, padding_value=1)
#     ocr_attention_mask = pad_sequence(ocr_attention_mask, batch_first=True, padding_value=0)
#     ocr_bboxes = pad_sequence(ocr_bboxes, batch_first=True, padding_value=0)

#     collated_batch = dataloader.default_collate(batch)

#     collated_batch['description'] = desc
#     collated_batch['ocr_input_ids'] = ocr_input_ids
#     collated_batch['ocr_attention_mask'] = ocr_attention_mask
#     collated_batch['ocr_bboxes'] = ocr_bboxes
#     collated_batch['fig_id'] = fig_id
#     collated_batch['img'] = img

#     return collated_batch



# #why is size 224????????
# def get_img_transforms(mode='default', im_size=[224, 224]):
#     if mode == 'default':
#         t = transforms.Compose([
#             transforms.Resize(im_size),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#         ])
    
#     return t



# class PatentDescDataset(Dataset):

#     def __init__(self, split='test_ids',
#                  desc_type='dd',
#                  ocr_only=False,
#                  data_dir=None,
#                  data_len=-1):

#         assert split in ['train', 'val', 'test','mini_train',"test_ids"], RuntimeError(f"Invalid dataset split {split}")
#         self.split = split

#         self.desc_type = desc_type

#         split_files_loc = os.path.join(data_dir, 'splits')
#         with open(os.path.join(split_files_loc, f'{split}.txt')) as f:
#             self.fnames = set([x.strip() for x in f.readlines()])
        
#         with open(os.path.join(data_dir, 'PatentDesc-355k.json')) as f:
#             self.descriptions = {k: v[desc_type+'_description'].strip() for k,v in json.load(f).items() if v[desc_type+'_description'].strip()!=''}
        
#         self.fnames = list(self.fnames.intersection(set(self.descriptions.keys())))
        
#         self.img_dir = os.path.join(data_dir, 'test/images')

#         with open(os.path.join(data_dir, 'test/ocr.json'), 'r') as f:
#             self.ocr = json.load(f)

#         self.num_samples = len(self.fnames) if data_len == -1 else data_len

#         self.im_transform = get_img_transforms()

#         self.ocr_only = ocr_only

#     def __len__(self):
#         return self.num_samples

#     def __getitem__(self, idx):
#         fig_id = self.fnames[idx]

#         img = None
#         if not self.ocr_only:
#             img = Image.open(os.path.join(self.img_dir, f'{fig_id}.png')).convert('RGB')
		
#         ocr_input_ids = self.ocr[fig_id+'.png']['input_ids'][0]
#         ocr_attention_mask = self.ocr[fig_id+'.png']['attention_mask'][0]
#         ocr_bboxes = self.ocr[fig_id+'.png']['bbox'][0]

#         if len(ocr_input_ids) > 512:
#             ocr_input_ids = ocr_input_ids[:511] + [ocr_input_ids[-1]]
#             ocr_attention_mask = ocr_attention_mask[:511] + [ocr_attention_mask[-1]]
#             ocr_bboxes = ocr_bboxes[:511] + [ocr_bboxes[-1]]
        
#         res = {
#             'fig_id': fig_id,
#             'ocr_input_ids': torch.tensor(ocr_input_ids),
#             'ocr_attention_mask': torch.tensor(ocr_attention_mask),
#             'ocr_bboxes': torch.tensor(ocr_bboxes),
#             'description': self.descriptions[fig_id],
# 	        'image_id': fig_id
#         }

#         if not self.ocr_only:
#             res.update({'img': img})
        
#         return res

# #best one yet
# import os
# import json

# import torch
# from PIL import Image
# from torch.nn.utils.rnn import pad_sequence
# from torch.utils.data import Dataset

# # Maps a split file name -> the folder holding that split's images/ocr.json.
# # ADJUST if your folder layout differs (e.g. 'train/images', 'val/images').
# SPLIT_TO_DIR = {
#     'train': 'train',
#     'mini_train': 'train',
#     'val': 'val',
#     'test': 'test',
#     'test_ids': 'test',
#     'image_ids':'image_ids'
# }

# OCR_PAD_ID = 1  # LayoutLMv3 / RoBERTa-style pad token id
# OCR_MAX_LEN = 512


# def custom_collate(batch):
#     """Pads OCR tensors and keeps PIL images / strings as plain python lists."""
#     collated = {
#         'description': [b['description'] for b in batch],
#         'fig_id': [b['fig_id'] for b in batch],
#         'ocr_input_ids': pad_sequence(
#             [b['ocr_input_ids'] for b in batch], batch_first=True, padding_value=OCR_PAD_ID),
#         'ocr_attention_mask': pad_sequence(
#             [b['ocr_attention_mask'] for b in batch], batch_first=True, padding_value=0),
#         'ocr_bboxes': pad_sequence(
#             [b['ocr_bboxes'] for b in batch], batch_first=True, padding_value=0),
#     }
#     if batch[0].get('img') is not None:
#         collated['img'] = [b['img'] for b in batch]
#     return collated


# class PatentDescDataset(Dataset):

#     def __init__(self, split='image_ids',
#                  desc_type='dd',
#                  ocr_only=False,
#                  data_dir=None,
#                  data_len=-1,
#                  split_dir=None):
#         """
#         split:     one of SPLIT_TO_DIR keys (reads splits/<split>.txt)
#         split_dir: optional override for the folder containing images/ and ocr.json
#         data_len:  -1 for all samples, otherwise use the first data_len (sorted) samples
#         """
#         if split not in SPLIT_TO_DIR:
#             raise ValueError(f"Invalid dataset split {split}; expected one of {list(SPLIT_TO_DIR)}")
#         if data_dir is None:
#             raise ValueError("data_dir is required")

#         self.split = split
#         self.desc_type = desc_type
#         self.ocr_only = ocr_only

#         # ---- split ids ----
#         with open(os.path.join(data_dir, 'splits', f'{split}.txt')) as f:
#             split_ids = {x.strip() for x in f if x.strip()}

#         # ---- descriptions ----
#         key = desc_type + '_description'
#         with open(os.path.join(data_dir, 'PatentDesc-355k.json')) as f:
#             raw = json.load(f)
#         self.descriptions = {
#             k: v[key].strip() for k, v in raw.items()
#             if key in v and v[key].strip() != ''
#         }
#         del raw

#         # ---- images / OCR for THIS split (previously hardcoded to 'test') ----
#         folder = split_dir or SPLIT_TO_DIR[split]
#         self.img_dir = os.path.join(data_dir, folder, 'images')
#         with open(os.path.join(data_dir, folder, 'paddle_ocr.json'), 'r') as f:
#             self.ocr = json.load(f)

#         # Keep only ids that have a description AND OCR. sorted() => deterministic order.
#         candidates = split_ids.intersection(self.descriptions.keys())
#         self.fnames = sorted(k for k in candidates if f'{k}.png' in self.ocr)
#         dropped = len(candidates) - len(self.fnames)
#         if dropped:
#             print(f"[PatentDescDataset] dropped {dropped} ids with no OCR entry")

#         if data_len != -1:
#             self.fnames = self.fnames[:data_len]
#         self.num_samples = len(self.fnames)

#     def __len__(self):
#         return self.num_samples

#     def __getitem__(self, idx):
#         fig_id = self.fnames[idx]

#         img = None
#         if not self.ocr_only:
#             img = Image.open(os.path.join(self.img_dir, f'{fig_id}.png')).convert('RGB')

#         entry = self.ocr[fig_id + '.png']
#         ocr_input_ids = entry['input_ids'][0]
#         ocr_attention_mask = entry['attention_mask'][0]
#         ocr_bboxes = entry['bbox'][0]

#         # Truncate to 512 but keep the final token (</s>)
#         if len(ocr_input_ids) > OCR_MAX_LEN:
#             ocr_input_ids = ocr_input_ids[:OCR_MAX_LEN - 1] + [ocr_input_ids[-1]]
#             ocr_attention_mask = ocr_attention_mask[:OCR_MAX_LEN - 1] + [ocr_attention_mask[-1]]
#             ocr_bboxes = ocr_bboxes[:OCR_MAX_LEN - 1] + [ocr_bboxes[-1]]

#         res = {
#             'fig_id': fig_id,
#             'ocr_input_ids': torch.tensor(ocr_input_ids, dtype=torch.long),
#             'ocr_attention_mask': torch.tensor(ocr_attention_mask, dtype=torch.long),
#             'ocr_bboxes': torch.tensor(ocr_bboxes, dtype=torch.long),
#             'description': self.descriptions[fig_id],
#         }
#         if img is not None:
#             res['img'] = img
#         return res


import os
import json

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

IMAGES_DIR = 'DATASET/aditi/orientation_fixed'
OCR_PATH = 'DATASET/paddle_ocr_no_edit_filt.json'
IMAGE_IDS_PATH = 'DATASET/aditi/image_ids.txt'
DESCRIPTION_PATH = 'DATASET/aditi/06_qwen_selected_gt.json'


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

OCR_PAD_ID = 1
OCR_MAX_LEN = 512


# ---------------------------------------------------------
# CUSTOM COLLATE FUNCTION
# ---------------------------------------------------------

def custom_collate(batch):
    """
    Pads OCR tensors and keeps PIL images and strings
    as Python lists.
    """

    collated_batch = {
        'description': [
            b['description'] for b in batch
        ],

        'fig_id': [
            b['fig_id'] for b in batch
        ],

        'ocr_input_ids': pad_sequence(
            [b['ocr_input_ids'] for b in batch],
            batch_first=True,
            padding_value=OCR_PAD_ID
        ),

        'ocr_attention_mask': pad_sequence(
            [b['ocr_attention_mask'] for b in batch],
            batch_first=True,
            padding_value=0
        ),

        'ocr_bboxes': pad_sequence(
            [b['ocr_bboxes'] for b in batch],
            batch_first=True,
            padding_value=0
        ),
    }

    if batch[0].get('img') is not None:
        collated_batch['img'] = [
            b['img'] for b in batch
        ]

    return collated_batch


# ---------------------------------------------------------
# PATENT DESCRIPTION DATASET
# ---------------------------------------------------------

class PatentDescDataset(Dataset):

    def __init__(
        self,
        split='image_ids',
        desc_type='dd',
        ocr_only=False,
        data_dir='DATASET',
        data_len=-1,
    ):

        self.split = split
        self.desc_type = desc_type
        self.ocr_only = ocr_only

        # -------------------------------------------------
        # LOAD IMAGE IDS
        # -------------------------------------------------

        with open(IMAGE_IDS_PATH, 'r') as f:
            split_ids = {
                line.strip()
                for line in f
                if line.strip()
            }

        print(f"Image IDs loaded: {len(split_ids)}")

        # -------------------------------------------------
        # LOAD DESCRIPTIONS
        # -------------------------------------------------

        with open(DESCRIPTION_PATH, 'r') as f:
            raw = json.load(f)

        self.descriptions = {
            item['image_id']: item['ground_truth_description'].strip()
            for item in raw
            if item.get('image_id')
            and item.get('ground_truth_description')
            and item['ground_truth_description'].strip()
        }

        del raw

        print(
            f"Descriptions loaded: {len(self.descriptions)}"
        )

        # -------------------------------------------------
        # LOAD OCR DATA
        # -------------------------------------------------

        self.img_dir = IMAGES_DIR

        with open(OCR_PATH, 'r') as f:
            self.ocr = json.load(f)

        print(f"OCR entries loaded: {len(self.ocr)}")

        # -------------------------------------------------
        # MATCH IDS ACROSS ALL THREE SOURCES
        # -------------------------------------------------

        candidates = split_ids.intersection(
            self.descriptions.keys()
        )

        self.fnames = sorted(
            fig_id
            for fig_id in candidates
            if f'{fig_id}.png' in self.ocr
        )

        dropped = len(candidates) - len(self.fnames)

        if dropped:
            print(
                f"[PatentDescDataset] Dropped {dropped} "
                "IDs without OCR entries."
            )

        # -------------------------------------------------
        # OPTIONAL DATASET LIMIT
        # -------------------------------------------------

        if data_len != -1:
            self.fnames = self.fnames[:data_len]

        self.num_samples = len(self.fnames)

        print(
            f"Final dataset size: {self.num_samples}"
        )

        # -------------------------------------------------
        # CHECK IMAGE AVAILABILITY
        # -------------------------------------------------

        missing_images = [
            fig_id
            for fig_id in self.fnames
            if not os.path.isfile(
                os.path.join(
                    self.img_dir,
                    f'{fig_id}.png'
                )
            )
        ]

        if missing_images:
            print(
                f"Warning: {len(missing_images)} "
                "images are missing."
            )
            print(
                "Examples:",
                missing_images[:5]
            )


    def __len__(self):
        return self.num_samples


    def __getitem__(self, idx):

        fig_id = self.fnames[idx]

        # -------------------------------------------------
        # LOAD IMAGE
        # -------------------------------------------------

        img = None

        if not self.ocr_only:

            image_path = os.path.join(
                self.img_dir,
                f'{fig_id}.png'
            )

            img = Image.open(
                image_path
            ).convert('RGB')

        # -------------------------------------------------
        # LOAD OCR
        # -------------------------------------------------

        entry = self.ocr[fig_id + '.png']

        ocr_input_ids = entry['input_ids'][0]
        ocr_attention_mask = entry['attention_mask'][0]
        ocr_bboxes = entry['bbox'][0]

        # -------------------------------------------------
        # TRUNCATE OCR TO 512 TOKENS
        # Preserve the final special token.
        # -------------------------------------------------

        if len(ocr_input_ids) > OCR_MAX_LEN:

            ocr_input_ids = (
                ocr_input_ids[:OCR_MAX_LEN - 1]
                + [ocr_input_ids[-1]]
            )

            ocr_attention_mask = (
                ocr_attention_mask[:OCR_MAX_LEN - 1]
                + [ocr_attention_mask[-1]]
            )

            ocr_bboxes = (
                ocr_bboxes[:OCR_MAX_LEN - 1]
                + [ocr_bboxes[-1]]
            )

        # -------------------------------------------------
        # CREATE SAMPLE
        # -------------------------------------------------

        res = {
            'fig_id': fig_id,

            'ocr_input_ids': torch.tensor(
                ocr_input_ids,
                dtype=torch.long
            ),

            'ocr_attention_mask': torch.tensor(
                ocr_attention_mask,
                dtype=torch.long
            ),

            'ocr_bboxes': torch.tensor(
                ocr_bboxes,
                dtype=torch.long
            ),

            'description': self.descriptions[fig_id],
        }

        if img is not None:
            res['img'] = img

        return res


# ---------------------------------------------------------
# DATASET TEST
# ---------------------------------------------------------

if __name__ == '__main__':

    from torch.utils.data import DataLoader

    dataset = PatentDescDataset(
        split='image_ids',
        desc_type='dd',
        ocr_only=False,
        data_len=-1
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=custom_collate,
        num_workers=0
    )

    # Inspect one batch
    batch = next(iter(loader))

    print("\nBatch verification:")
    print("Number of images:", len(batch['fig_id']))
    print("OCR input IDs shape:", batch['ocr_input_ids'].shape)
    print("OCR attention mask shape:", batch['ocr_attention_mask'].shape)
    print("OCR bounding boxes shape:", batch['ocr_bboxes'].shape)
    print("Number of descriptions:", len(batch['description']))
    print("Image size:", batch['img'][0].size)

    print("\nFirst figure ID:", batch['fig_id'][0])
    print("\nFirst description:")
    print(batch['description'][0][:300])

