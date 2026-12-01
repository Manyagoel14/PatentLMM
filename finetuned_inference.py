# from dataset import PatentDescDataset, custom_collate
# from torch.utils.data import DataLoader
# from transformers import AutoTokenizer
# from llava import *
# import torch
# import argparse
# import json
# import tqdm
# from peft import LoraConfig, get_peft_model
# from typing import Dict, Optional, Sequence, List
# from dataclasses import dataclass, field


# @dataclass
# class ModelArguments:
#     model_name_or_path: Optional[str] = field(default="liuhaotian/llava-v1.5-7b")
#     version: Optional[str] = field(default="v1")
#     freeze_backbone: bool = field(default=False)
#     tune_mm_mlp_adapter: bool = field(default=False)
#     vision_tower: Optional[str] = field(default='microsoft/layoutlmv3-large')
#     mm_vision_select_layer: Optional[int] = field(default=-2)
#     pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
#     mm_projector_type: Optional[str] = field(default='mlp2x_gelu')
#     mm_use_im_start_end: bool = field(default=False)
#     mm_use_im_patch_token: bool = field(default=False)
#     mm_vision_select_feature: Optional[str] = field(default="patch")

# def tokenizer_image_token(prompt, tokenizer, image_token_index=-200, return_tensors=None):
#     prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split('<image>')]

#     def insert_separator(X, sep):
#         return [ele for sublist in zip(X, [sep]*len(X)) for ele in sublist][:-1]

#     input_ids = []
#     offset = 0
#     if len(prompt_chunks) > 0 and len(prompt_chunks[0]) > 0 and prompt_chunks[0][0] == tokenizer.bos_token_id:
#         offset = 1
#         input_ids.append(prompt_chunks[0][0])

#     for x in insert_separator(prompt_chunks, [image_token_index] * (offset + 1)):
#         input_ids.extend(x[offset:])

#     ##### change here for detailed description
#     # line47:  return torch.tensor(input_ids, dtype=torch.long)
#     if return_tensors is not None:
#         if return_tensors == 'pt':
#             return torch.tensor(input_ids, dtype=torch.long)
#         raise ValueError(f'Unsupported tensor type: {return_tensors}')
#     return input_ids


# def find_all_linear_names(model):
#     cls = torch.nn.Linear
#     lora_module_names = set()
#     multimodal_keywords = ['mm_projector', 'vision_tower', 'vision_resampler']
#     for name, module in model.named_modules():
#         if any(mm_keyword in name for mm_keyword in multimodal_keywords):
#             continue
#         if isinstance(module, cls):
#             names = name.split('.')
#             lora_module_names.add(names[0] if len(names) == 1 else names[-1])

#     if 'lm_head' in lora_module_names: # needed for 16-bit
#         lora_module_names.remove('lm_head')
#     return list(lora_module_names)

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--batch_size", type=int, default=8, help="Batch size for processing (default: 4)")
#     parser.add_argument("--path_to_ckp", type=str, required=True, help="Path to global_step/mp_rank_00_model_states.pt from checkpoint")
#     parser.add_argument("--data_dir", type=str, required=True)
#     parser.add_argument("--desc_type", type=str, required=True)
#     parser.add_argument("--output_file", type=str, required=True)

#     args = parser.parse_args()

#     test_ds = PatentDescDataset('test_ids', desc_type=args.desc_type, data_dir=args.data_dir, data_len=-1)

#     test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=8, pin_memory=True, collate_fn=custom_collate)
                
#     tokenizer = AutoTokenizer.from_pretrained("liuhaotian/llava-v1.5-7b", fast=False)
    
#     model = LlavaLlamaForCausalLM.from_pretrained("liuhaotian/llava-v1.5-7b")

#     lora_config = LoraConfig(
#             r=128,
#             lora_alpha=256,
#             target_modules=find_all_linear_names(model),
#             lora_dropout=0.,
#             bias="none",
#             task_type="CAUSAL_LM",
#         )
#     # model.to(torch.bfloat16)

#     model_args = ModelArguments()

#     model = get_peft_model(model, lora_config)
#     model.get_model().initialize_vision_modules(
#             model_args=model_args,
#             fsdp=None
#         )

#     vision_tower = model.get_vision_tower()
#     # vision_tower.to(torch.bfloat16)

#     model.config.mm_use_im_start_end = False
#     model.config.mm_projector_lr = 2e-5
#     model.config.mm_use_im_patch_token = False
#     model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)
#     model.config.image_aspect_ratio = 'pad'
#     model.config.tokenizer_padding_side = 'right'
#     model.config.tokenizer_model_max_length = 2048

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     model.load_state_dict(torch.load(args.path_to_ckp)['module'])
#     model = model.to(device)
#     model.eval()

#     processor = vision_tower.processor

#     prompt = f"USER: <image>\nWrite a {args.desc_type} description for this patent image. ASSISTANT:"

#     generated_descriptions = {}
    
#     for batch in tqdm.tqdm(test_dl):
#         inputs = processor(batch['img'], return_tensors='pt')
        
#         inputs['images'] = inputs.pop('pixel_values').to(device)
#         inputs['input_ids'] = torch.stack([tokenizer_image_token(p, tokenizer, return_tensors='pt') for p in [prompt]*args.batch_size], dim=0).to(device)
#         inputs['ocr_input_ids'] = batch['ocr_input_ids'].to(device)
#         inputs['ocr_attention_mask'] = batch['ocr_attention_mask'].to(device)
#         inputs['ocr_bboxes'] = batch['ocr_bboxes'].to(device)

#         description_ids = model.generate(
#                         **inputs,
#                         max_new_tokens=512,
#                         do_sample=False,
#                         num_beams=1,
#                         use_cache=True,
#                     )
#         description_ids[description_ids == -200] = 1
#         description_text = tokenizer.batch_decode(description_ids, clean_up_tokenization_spaces=False)
        
#         # print(description_text)
#         for i in range(len(batch['fig_id'])):
#             generated_descriptions[batch['fig_id'][i]] = description_text[i].split('ASSISTANT:')[-1].replace('</s>', '').strip()

#         with open(args.output_file, "w") as outfile:
#             json.dump(generated_descriptions, outfile, indent=2)
import argparse
import json
from dataclasses import dataclass, field
from typing import Optional

import torch
import tqdm
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, LogitsProcessorList,
                          RepetitionPenaltyLogitsProcessor)

from dataset import PatentDescDataset, custom_collate
from llava import *  # noqa: F401,F403  (provides LlavaLlamaForCausalLM)

IMAGE_TOKEN_INDEX = -200


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="liuhaotian/llava-v1.5-7b")
    version: Optional[str] = field(default="v1")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    vision_tower: Optional[str] = field(default='microsoft/layoutlmv3-large')
    mm_vision_select_layer: Optional[int] = field(default=-2)
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default='mlp2x_gelu')
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=False)
    mm_vision_select_feature: Optional[str] = field(default="patch")


def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX, return_tensors=None):
    prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split('<image>')]

    def insert_separator(X, sep):
        return [ele for sublist in zip(X, [sep] * len(X)) for ele in sublist][:-1]

    input_ids = []
    offset = 0
    if len(prompt_chunks) > 0 and len(prompt_chunks[0]) > 0 and prompt_chunks[0][0] == tokenizer.bos_token_id:
        offset = 1
        input_ids.append(prompt_chunks[0][0])

    for x in insert_separator(prompt_chunks, [image_token_index] * (offset + 1)):
        input_ids.extend(x[offset:])

    if return_tensors is not None:
        if return_tensors == 'pt':
            return torch.tensor(input_ids, dtype=torch.long)
        raise ValueError(f'Unsupported tensor type: {return_tensors}')
    return input_ids


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    multimodal_keywords = ['mm_projector', 'vision_tower', 'vision_resampler']
    for name, module in model.named_modules():
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names:  # needed for 16-bit
        lora_module_names.remove('lm_head')
    return list(lora_module_names)


class SafeRepetitionPenalty(RepetitionPenaltyLogitsProcessor):
    """HF's version gathers scores at input_ids, which crashes on CUDA when input_ids
    contains the LLaVA image placeholder (-200). Clamp negatives to 0 (<unk>) first."""

    def __call__(self, input_ids, scores):
        ids = input_ids.clamp(min=0)
        score = torch.gather(scores, 1, ids)
        score = torch.where(score < 0, score * self.penalty, score / self.penalty)
        return scores.scatter(1, ids, score)


def clean_output(text):
    """Return only the assistant's answer."""
    if 'ASSISTANT:' in text:
        text = text.split('ASSISTANT:')[-1]
    return text.replace('</s>', '').replace('<s>', '').strip()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--path_to_ckp", type=str, required=True,
                        help="Path to global_step/mp_rank_00_model_states.pt from checkpoint")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--desc_type", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--num_beams", type=int, default=1,
                        help="Beam search >1 may need testing with the custom OCR kwargs")
    parser.add_argument("--repetition_penalty", type=float, default=1.15)#was 1
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3)#was 3
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"],
                        help="Use the dtype you trained with (bf16 for DeepSpeed bf16)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device.type == "cpu":
        dtype = torch.float32

    test_ds = PatentDescDataset('test_ids', desc_type=args.desc_type, data_dir=args.data_dir, data_len=-1)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=8,
                         pin_memory=True, collate_fn=custom_collate)

    tokenizer = AutoTokenizer.from_pretrained("liuhaotian/llava-v1.5-7b", use_fast=False)
    model = LlavaLlamaForCausalLM.from_pretrained("liuhaotian/llava-v1.5-7b")

    # NOTE: LoRA config MUST match training (same r / target modules) or the checkpoint won't load.
    lora_config = LoraConfig(
        r=128,
        lora_alpha=256,
        target_modules=find_all_linear_names(model),
        lora_dropout=0.,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model_args = ModelArguments()
    model = get_peft_model(model, lora_config)
    model.get_model().initialize_vision_modules(model_args=model_args, fsdp=None)

    vision_tower = model.get_vision_tower()

    model.config.mm_use_im_start_end = False
    model.config.mm_projector_lr = 2e-5
    model.config.mm_use_im_patch_token = False
    model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)
    model.config.image_aspect_ratio = 'pad'
    model.config.tokenizer_padding_side = 'right'
    model.config.tokenizer_model_max_length = 2048

    # Load checkpoint on CPU first, report mismatches instead of failing silently
    ckpt = torch.load(args.path_to_ckp, map_location='cpu')['module']
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    print(f"Checkpoint loaded. missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    if missing:
        print("  e.g. missing:", missing[:5])
    if unexpected:
        print("  e.g. unexpected:", unexpected[:5])
    del ckpt

    model = model.to(device=device, dtype=dtype)
    model.eval()

    processor = vision_tower.processor

    prompt = f"USER: <image>\nWrite a {args.desc_type} description for this patent image. ASSISTANT:"

    prompt_ids = tokenizer_image_token(prompt, tokenizer, return_tensors='pt')
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.unk_token_id

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        num_beams=args.num_beams,
    )
    if args.repetition_penalty != 1.0:
        gen_kwargs['logits_processor'] = LogitsProcessorList(
            [SafeRepetitionPenalty(args.repetition_penalty)])
    if args.do_sample:
        gen_kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
    else:
        gen_kwargs.update(do_sample=False)
    if args.num_beams > 1:
        gen_kwargs['early_stopping'] = True

    generated_descriptions = {}
    # for batch in tqdm.tqdm(test_dl):
    #     bs = len(batch['img'])

    #     prompts = []

    #     for i in range(bs):
    #         ocr_text = batch['ocr_words'][i]

    #         prompt = f"""USER: <image>
    # OCR text detected in the figure (may contain errors):
    # {ocr_text}

    # Write a concise {args.desc_type} description of this patent figure.

    # Requirements:
    # 1. Begin with "Fig. X shows a ..."
    # 2. Describe the primary subject, components, and their relationships.
    # 3. Include clearly legible OCR labels and text, preserving their exact wording wherever possible.
    # 4. Ignore garbled, repetitive, or nonsensical OCR text.
    # 5. Do not invent details.
    # 6. Keep the description concise and to the point.

    # ASSISTANT:"""

    #         prompts.append(
    #             tokenizer_image_token(prompt, tokenizer, return_tensors='pt')
    #         )

    #     inputs = processor(batch['img'], return_tensors='pt')
    #     inputs['images'] = inputs.pop('pixel_values').to(device, dtype=dtype)
    #     inputs['input_ids'] = torch.stack(prompts).to(device)

    #     inputs['ocr_input_ids'] = batch['ocr_input_ids'].to(device)
    #     inputs['ocr_attention_mask'] = batch['ocr_attention_mask'].to(device)
    #     inputs['ocr_bboxes'] = batch['ocr_bboxes'].to(device)
    for batch in tqdm.tqdm(test_dl):
        bs = len(batch['img'])  # actual batch size (last batch may be smaller)

        inputs = processor(batch['img'], return_tensors='pt')
        inputs['images'] = inputs.pop('pixel_values').to(device=device, dtype=dtype)
        inputs['input_ids'] = prompt_ids.unsqueeze(0).repeat(bs, 1).to(device)
        inputs['ocr_input_ids'] = batch['ocr_input_ids'].to(device)
        inputs['ocr_attention_mask'] = batch['ocr_attention_mask'].to(device)
        inputs['ocr_bboxes'] = batch['ocr_bboxes'].to(device)
    

        with torch.no_grad():
            description_ids = model.generate(**inputs, **gen_kwargs)
        description_ids = description_ids.clone()

        # Replace the image placeholder so decoding doesn't fail, then drop special tokens
        description_ids[description_ids == IMAGE_TOKEN_INDEX] = pad_id
        description_text = tokenizer.batch_decode(
            description_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        for i in range(bs):
            generated_descriptions[batch['fig_id'][i]] = clean_output(description_text[i])

        # Save incrementally so a crash doesn't lose progress
        with open(args.output_file, "w") as outfile:
            json.dump(generated_descriptions, outfile, indent=2)

    print(f"Wrote {len(generated_descriptions)} descriptions to {args.output_file}")