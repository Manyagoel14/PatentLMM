from model import PatentMME
from dataset import HUPDdataset, alias_annotation_keys, Collator, has_annotation
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
import os
import argparse
import datetime
import wandb
import json
import torch
from pathlib import Path

from loss_log_callback import PatentMMELossLogger


REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT.parent


def resolve_path(path_str):
    """Resolve a path whether we were launched from PatentMME or its parent (PatentLMM)."""
    p = Path(path_str)
    if p.is_absolute():
        return str(p)
    posix = p.as_posix()
    for base in (Path.cwd(), DATA_ROOT, REPO_ROOT):
        candidate = (base / p).resolve()
        if candidate.exists():
            return str(candidate)
    if posix.startswith("DATASET/") or posix.startswith("DATASET\\"):
        return str((DATA_ROOT / p).resolve())
    return str((REPO_ROOT / p).resolve())


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def remap_split_paths(lines, images_dir):
    images_dir = Path(images_dir)
    remapped = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        name = Path(raw).name
        remapped.append(str(images_dir / name))
    return remapped


def keep(path, *dicts):
    return all(has_annotation(d, path) for d in dicts)


def sample_keys(mapping, n=3):
    keys = [k for k in mapping.keys() if not str(k).startswith("_")]
    return keys[:n]



if __name__ == '__main__':
    torch.set_float32_matmul_precision("high")
    parser = argparse.ArgumentParser()
    # parser.add_argument("--hupd_imgs_dir", required=True)
    parser.add_argument("--hupd_train_val_dir", help='path to the folder containing train.txt and val.txt', default='DATASET/splits/')
    parser.add_argument("--train_split_file", default="train_length_filtered.txt", help="Filename inside hupd_train_val_dir")
    parser.add_argument("--val_split_file", default="val_length_filtered.txt", help="Filename inside hupd_train_val_dir")
    parser.add_argument("--train_images_dir", default="DATASET/edit_final_images_train",
                        help="Enhanced train images (looked up by filename from the split list)")
    parser.add_argument("--val_images_dir", default="DATASET/final_dataset_images(currently_val_and_test)",
                        help="Enhanced val/test images (looked up by filename from the split list)")
    parser.add_argument("--ocr_file", help='path to json file with word-level ocr', default='DATASET/ocr.json')
    parser.add_argument("--val_ocr_file", default="DATASET/ocr.json", help="Val OCR JSON; defaults to --ocr_file if omitted")
    parser.add_argument("--scaled_anns_file", help='path to json file with scaled frcnn annotations', default='annotations/scaled_annotations.json')
    parser.add_argument("--pch_gt_file", help='path to file containing ground truth annotations for patch classification head', default='annotations/pch_annotations.json')
    parser.add_argument("--tna_gt_file", help='path to file containing ground truth annotations for text node alignment', default='annotations/new_combined_tna_annotations.json')
    parser.add_argument("--tna_nodeid_patch_map_file", help='path to file containing nodeid to patch mapping for tna', default='annotations/new_combined_nodeid_patches_map.json')
    parser.add_argument("--val_scaled_anns_file", default="annotations/val_only/scaled_annotations.json")
    parser.add_argument("--val_pch_gt_file", default="annotations/val_only/pch_annotations.json")
    parser.add_argument("--val_tna_gt_file", default="annotations/val_only/new_combined_tna_annotations.json")
    parser.add_argument("--val_tna_nodeid_patch_map_file", default="annotations/val_only/new_combined_nodeid_patches_map.json")
    parser.add_argument("--vqgan_ckpt_path", default='ocr-vqgan/checkpoints/ocr-vqgan-f16-c16384-d256/last.ckpt')

    parser.add_argument("--vqgan_config_path", default='ocr-vqgan/configs/copy.yaml')

    parser.add_argument("--train_head_only", type=bool, default=False)
    parser.add_argument("--calc_pch_loss", type=bool, default=False)
    parser.add_argument("--calc_tna_loss", type=bool, default=False)
    parser.add_argument("--n_nodes", type=int, default=25, help='Max. number of nodes assumed per image')

    parser.add_argument("--grad_accumulation_steps", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4, help="Per-GPU batch size (not the global/effective batch)")
    parser.add_argument("--devices", type=int, default=1, help="Number of GPUs. Lightning DDP spawns one process per GPU.")

    #### defaults from the paper & ocr-vqgan
    parser.add_argument("--image_size", type=int, default=384)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--n_classes_frcnn", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--betas", type=tuple, default=(0.9, 0.98))
    parser.add_argument("--max_epochs", type=int, default=12)
    parser.add_argument("--warmup_steps", type=int, default=10_000)
    parser.add_argument("--resume_from_ckpt", type=str, default='')

    args = parser.parse_args()

    args.hupd_train_val_dir = resolve_path(args.hupd_train_val_dir)
    args.train_images_dir = resolve_path(args.train_images_dir)
    args.val_images_dir = resolve_path(args.val_images_dir)
    args.ocr_file = resolve_path(args.ocr_file)
    args.val_ocr_file = resolve_path(args.val_ocr_file) if args.val_ocr_file else args.ocr_file
    args.scaled_anns_file = resolve_path(args.scaled_anns_file)
    args.pch_gt_file = resolve_path(args.pch_gt_file)
    args.tna_gt_file = resolve_path(args.tna_gt_file)
    args.tna_nodeid_patch_map_file = resolve_path(args.tna_nodeid_patch_map_file)
    args.val_scaled_anns_file = resolve_path(args.val_scaled_anns_file)
    args.val_pch_gt_file = resolve_path(args.val_pch_gt_file)
    args.val_tna_gt_file = resolve_path(args.val_tna_gt_file)
    args.val_tna_nodeid_patch_map_file = resolve_path(args.val_tna_nodeid_patch_map_file)
    args.vqgan_ckpt_path = resolve_path(args.vqgan_ckpt_path)
    args.vqgan_config_path = resolve_path(args.vqgan_config_path)
    
    ## DATA
    with open(os.path.join(args.hupd_train_val_dir, args.train_split_file), 'r') as f:
        ims_paths_train = f.read().splitlines()
    with open(os.path.join(args.hupd_train_val_dir, args.val_split_file), 'r') as f:
        ims_paths_val = f.read().splitlines()

    ims_paths_train = remap_split_paths(ims_paths_train, args.train_images_dir)
    ims_paths_val = remap_split_paths(ims_paths_val, args.val_images_dir)

    ocr_data = alias_annotation_keys(load_json(args.ocr_file))
    block_annotations = alias_annotation_keys(load_json(args.scaled_anns_file))
    pch_annotations = alias_annotation_keys(load_json(args.pch_gt_file))
    tna_annotations = alias_annotation_keys(load_json(args.tna_gt_file))
    tna_nodeid_patch_map = alias_annotation_keys(load_json(args.tna_nodeid_patch_map_file))

    def load_json_or_fallback(path, fallback, label):
        if Path(path).exists():
            return load_json(path)
        print(f"Warning: {label} not found at {path}; using the train file instead")
        return fallback

    val_ocr_data = (
        ocr_data if args.val_ocr_file == args.ocr_file
        else alias_annotation_keys(load_json_or_fallback(args.val_ocr_file, ocr_data, "val OCR"))
    )
    val_block_annotations = alias_annotation_keys(
        load_json_or_fallback(args.val_scaled_anns_file, block_annotations, "val scaled anns")
    )
    val_pch_annotations = alias_annotation_keys(
        load_json_or_fallback(args.val_pch_gt_file, pch_annotations, "val pch")
    )
    val_tna_annotations = alias_annotation_keys(
        load_json_or_fallback(args.val_tna_gt_file, tna_annotations, "val tna")
    )
    val_tna_nodeid_patch_map = alias_annotation_keys(
        load_json_or_fallback(
            args.val_tna_nodeid_patch_map_file, tna_nodeid_patch_map, "val nodeid map"
        )
    )

    n_train_raw, n_val_raw = len(ims_paths_train), len(ims_paths_val)
    example_train_name = Path(ims_paths_train[0]).name if ims_paths_train else ""
    example_val_name = Path(ims_paths_val[0]).name if ims_paths_val else ""
    ims_paths_train = [
        p for p in ims_paths_train
        if keep(p, block_annotations, ocr_data, pch_annotations, tna_annotations, tna_nodeid_patch_map)
    ]
    ims_paths_val = [
        p for p in ims_paths_val
        if keep(
            p,
            val_block_annotations,
            val_ocr_data,
            val_pch_annotations,
            val_tna_annotations,
            val_tna_nodeid_patch_map,
        )
    ]
    print(
        f"Train images: {len(ims_paths_train)}/{n_train_raw} after annotation/OCR filter "
        f"(images_dir={args.train_images_dir})"
    )
    print(
        f"Val images: {len(ims_paths_val)}/{n_val_raw} after annotation/OCR filter "
        f"(images_dir={args.val_images_dir})"
    )
    if not ims_paths_train or not ims_paths_val:
        print("Key mismatch diagnostic:")
        print(f"  example train split name: {example_train_name}")
        print(f"  example val split name: {example_val_name}")
        print(f"  scaled keys: {sample_keys(block_annotations)}")
        print(f"  ocr keys: {sample_keys(ocr_data)}")
        print(f"  pch keys: {sample_keys(pch_annotations)}")
        print(f"  tna keys: {sample_keys(tna_annotations)}")
        print(f"  nodeid keys: {sample_keys(tna_nodeid_patch_map)}")
        print(f"  val scaled keys: {sample_keys(val_block_annotations)}")
        print(f"  val ocr keys: {sample_keys(val_ocr_data)}")
        raise SystemExit(
            "Train or val set is empty after matching split filenames to JSON keys. "
            "Lightning then fails with 'num_samples should be int but it actually was 0'."
        )

    train_ds = HUPDdataset(ims_paths_train, ocr_data,
                            block_annotations, pch_annotations,
                            tna_annotations, tna_nodeid_patch_map, 
                            args.image_size, args.patch_size, 
                            args.n_classes_frcnn, args.n_nodes, split='train',
                            images_dir=args.train_images_dir)

    val_ds = HUPDdataset(ims_paths_val, val_ocr_data,
                        val_block_annotations, val_pch_annotations,
                        val_tna_annotations, val_tna_nodeid_patch_map,
                        args.image_size, args.patch_size, 
                        args.n_classes_frcnn, args.n_nodes, split='val',
                        images_dir=args.val_images_dir)
    

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, collate_fn=Collator(args.image_size))
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, collate_fn=Collator(args.image_size))
    
    model = PatentMME(args.vqgan_config_path, args.vqgan_ckpt_path,
                        args.calc_pch_loss, args.calc_tna_loss,
                        args.train_head_only, args.image_size, 
                        args.patch_size, args.n_classes_frcnn, 
                        args.n_nodes, args.lr, args.betas, 
                        args.warmup_steps)
    
    if args.resume_from_ckpt != '':
        ckpt_path = resolve_path(args.resume_from_ckpt)
        sd = torch.load(ckpt_path, map_location='cpu')['state_dict']
        model.load_state_dict(sd)

    ckpt_dir = str(REPO_ROOT / f'step2_training')
    callbacks = [
        pl.callbacks.ModelCheckpoint(
            dirpath=ckpt_dir,
            monitor='val_total_loss',
            filename='PatentMME_new-epoch{epoch:02d}-val_loss={val_total_loss:.2f}',
            save_top_k=3,
            save_last=True
        ),
        PatentMMELossLogger(ckpt_dir),
    ]

    logger = WandbLogger(name=f'PatentMME_lr={args.lr}_bs={args.batch_size}_me={args.max_epochs}_pch={args.calc_pch_loss}_tna={args.calc_tna_loss}_train_head={args.train_head_only}', project="PatentMME")

    print(
        f"Effective batch size = batch_size ({args.batch_size}) "
        f"* grad_accumulation_steps ({args.grad_accumulation_steps}) "
        f"* devices ({args.devices}) = {args.batch_size * args.grad_accumulation_steps * args.devices}"
    )

    trainer = pl.Trainer(accelerator='gpu', devices=args.devices, max_epochs=args.max_epochs,
                        check_val_every_n_epoch=1, callbacks=callbacks,
                        strategy=pl.strategies.DDPStrategy(timeout=datetime.timedelta(seconds=3600), find_unused_parameters=True),
                        logger=logger,
                        accumulate_grad_batches=args.grad_accumulation_steps,
                        gradient_clip_val=1.0, 
                        precision="bf16-mixed")
    if trainer.global_rank == 0:
        logger.experiment.config.update(args)

    trainer.fit(model, train_dl, val_dl)