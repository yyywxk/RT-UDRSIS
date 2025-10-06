#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   evaluate_stitches.py
@Time    :   2024/12/28 21:55:19
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''

import torch
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '1,2,3'
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# os.environ['HF_HOME'] = '../pretrained_models/'
os.environ['MODELSCOPE_CACHE'] = '../pretrained_models/'

from image_stitch_evaluator import StitchEvaluatorWithInputs
import json
from pathlib import Path
import argparse

# cutlassF: no kernel found to launch! for Qwen2.5-VL-32B-Instruct
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)

def main():
    """Main function for running image stitch evaluation"""
    parser = argparse.ArgumentParser(description="Evaluate remote sensing image stitching quality")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration file")
    parser.add_argument("--result1", default='img',
                        help="Path to the first stitched image or directory of images")
    parser.add_argument("--result2", default=None,
                        help="Path to the second stitched image or directory of images")
    parser.add_argument("--input1", default='input1',
                        help="Path to first original image or directory of images")
    parser.add_argument("--input2", default='input2',
                        help="Path to second original image or directory of images")
    parser.add_argument("--model_save_path", default='test/img', help="Path to save results")
    parser.add_argument("--total", default=5996, type=int, help="total number of images")
    parser.add_argument("--max_retries", default=5,
                        type=int, help="max retries for LLM")
    parser.add_argument("--compare_com", action="store_true", default=True, help="Compare common images")
    args = parser.parse_args()
    print(args)
    
    # Initialize evaluator
    evaluator = StitchEvaluatorWithInputs(
        config_path=args.config, base_path=args.model_save_path, total=args.total, max_retries=args.max_retries)
    
    # Set up output path    
    if not os.path.exists(args.result1):
        raise FileNotFoundError(
            f"Error: The stitched path {args.result1} does not exist.")
    if not os.path.exists(args.input1):
        raise FileNotFoundError(
            f"Error: The stitched path {args.input1} does not exist.")
    if not os.path.exists(args.input2):
        raise FileNotFoundError(
            f"Error: The stitched path {args.input2} does not exist.")

    result_path1 = Path(args.result1)
    os.makedirs(args.model_save_path, exist_ok=True)
    output_path = os.path.join(args.model_save_path, "results.json")
    
    if args.result2 == None or not os.path.exists(args.result2):
        # Run evaluation
        if result_path1.is_file():
            results = evaluator.evaluate_single(
                str(result_path1),
                str(Path(args.input1)),
                str(Path(args.input2)),
            )
        else:
            results = evaluator.evaluate_batch(
                str(result_path1),
                str(Path(args.input1)),
                str(Path(args.input2)),
            )
    else:
        result_path2 = Path(args.result2)
        if result_path1.is_file():
            if result_path2.is_file():
                results = evaluator.compare_images(
                    str(result_path1),
                    str(result_path2),
                    str(Path(args.input1)),
                    str(Path(args.input2)),
                )
            else:
                raise RuntimeError(f"Error: The input path {args.input2} is a directory.")
        else:
            if not result_path2.is_file():
                if args.compare_com:
                    print("Compare common images")
                    results = evaluator.compare_directories_common(
                        str(result_path1),
                        str(result_path2),
                        str(Path(args.input1)),
                        str(Path(args.input2)),
                    )
                else:
                    print("Compare all images")
                    results = evaluator.compare_directories(
                        str(result_path1),
                        str(result_path2),
                        str(Path(args.input1)),
                        str(Path(args.input2)),
                    )
            else:
                raise RuntimeError(f"Error: The input path {args.input2} is an image.")
    
    # Save results
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Evaluation complete! Results saved to {output_path}")

if __name__ == "__main__":
    main() 