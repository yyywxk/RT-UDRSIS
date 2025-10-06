#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   image_stitch_evaluator.py
@Time    :   2024/12/28 22:49:55
@Author  :   yyywxk
@Email   :   qiulinwei@buaa.edu.cn
'''

# https://modelscope.cn/models/qwen/Qwen-VL-Chat/summary
# from transformers import AutoProcessor, AutoModelForCausalLM, AutoTokenizer
from qwen_vl_utils import process_vision_info
from modelscope import snapshot_download, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

import torch
from typing import Dict, Optional
import logging
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
import os
from datetime import datetime


class StitchEvaluatorWithInputs:
    def __init__(
        self,
        config_path: str = "config.yaml",
        base_path: str = "UDIS",
        total: int = 5996,
        max_retries: int = 5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize the StitchEvaluatorWithInputs with configuration.
        
        Args:
            config_path: Path to the configuration file
            base_path: Path to save results
            total: total number of images
            device: Device to run the model on
        """
        # Load configuration
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.base_path = base_path
        self.total = total
        self.max_retries = max_retries
        # Initialize logging
        self._setup_logging()
        self.failed_images = []

        # Set evaluation metrics
        self.metrics = self.config.get("metrics", [
            "seamline_visibility",
            "geometric_accuracy",
            "radiometric_consistency",
            "transformation_fidelity",
            "feature_preservation",
            "overall_quality"
        ])

        # Load multimodal LLM
        self.model_name = self.config["model"]["name"]
        self.logger.info(f"Loading {self.model_name}...")
        # Model-specific initialization
        if self.model_name == "Qwen/Qwen-VL-Chat":
            revision = 'v1.1.0'
            model_dir = snapshot_download(self.model_name, revision=revision)
            # torch.manual_seed(1234)
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir,
                trust_remote_code=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                # torch_dtype=torch.float16,
                fp16=True,
                device_map="auto",
                trust_remote_code=True,
            ).eval()
            self.model.generation_config = GenerationConfig.from_pretrained(
                model_dir,
                trust_remote_code=True,
                max_new_tokens=self.config["generation"]["max_new_tokens"],
                temperature=self.config["generation"]["temperature"],
                do_sample=self.config["generation"]["do_sample"]
            )
        elif self.model_name == "Qwen/Qwen2.5-VL-32B-Instruct":
            from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor
            from qwen_vl_utils import process_vision_info
            model_dir = snapshot_download(self.model_name)
            self.processor = AutoProcessor.from_pretrained(
                self.model_name, trust_remote_code=True)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                # attn_implementation="flash_attention_2",
                device_map="auto",
            )
        else:
            # self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
            # self.model = AutoModelForCausalLM.from_pretrained(
            #     model_name,
            #     torch_dtype=torch.float16,
            #     device_map="auto"
            # ).eval()
            raise ValueError(f"Unsupported model: {self.model_name}")
        
        self.device = device
        self.logger.info("Model loaded successfully")

    def _setup_logging(self):
        """Setup logging configuration"""
        self.logger = logging.getLogger("StitchEvaluator")
        self.logger.setLevel(logging.INFO)

        # Create logs directory if it doesn't exist
        log_dir = self.base_path / Path(self.config["paths"]["log_dir"])
        log_dir.mkdir(parents=True, exist_ok=True)

        # Add file handler
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_handler = logging.FileHandler(
            log_dir / f"evaluation_{current_time}.log")
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
        self.logger.addHandler(file_handler)

        # Add console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(
            '%(levelname)s: %(message)s'
        ))
        self.logger.addHandler(console_handler)

    def _generate_prompt(self, mode: str = "single") -> str:
        """
        Generate mode-specific evaluation prompt.
        
        Args:
            mode: Evaluation mode ('single', or 'comparison')
            
        Returns:
            str: Formatted prompt for the model
        """
        # Check if custom prompt exists in config
        prompts = self.config.get("prompts", {})
        format_requirement = "\nIMPORTANT: Please respond ONLY with a valid JSON object. Do not add any additional text before or after the JSON."

        if mode == "single":
            return prompts["single"] + format_requirement
        elif mode == "comparison":
            return prompts["comparison"] + format_requirement

    def _parse_response(self, response: str, mode: str = 'single') -> Dict:
        """Parse model response and validate metrics"""
        try:
            start_idx = response.find('{')
            end_idx = response.rindex('}') + 1
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                result = json.loads(json_str)

                if mode == 'single':
                    # ensure all metrics are present and are numbers
                    for metric in self.metrics:
                        if metric not in result or not isinstance(result[metric], (int, float)):
                            return None
                    return result
                elif mode == 'comparison':
                    # Validate required fields
                    required_fields = ["image1_scores",
                                       "image2_scores", "comparison_analysis"]
                    for field in required_fields:
                        if field not in result:
                            self.logger.warning(
                                f"Missing field in response: {field}")
                            if field.endswith("_scores"):
                                result[field] = {
                                    metric: 0 for metric in self.metrics}
                            else:
                                result[field] = "No analysis provided"

                    return result
                else:
                    raise ValueError(f"Cannot handle {mode} in response")

        except (json.JSONDecodeError, ValueError):
            return None
        return None

    def evaluate_single(self, image_path: str, source_path1: str, source_path2: str) -> Dict:
        """
        Evaluate a single stitched image with inputs.
        
        Args:
            image_path: Path to the stitched image
            source_path1: Path to the first original source images used for stitching
            source_path2: Path to the second original source images used for stitching
        Returns:
            Dict: Evaluation results
        """
        self.logger.info(f"Evaluating image: {image_path}")

        for attempt in range(self.max_retries):

            try:
                # Generate prompt
                prompt = self._generate_prompt("single")

                # Model-specific processing
                if self.model_name == "Qwen/Qwen-VL-Chat":
                    query = self.tokenizer.from_list_format([
                        {'image': image_path},
                        {'image': source_path1},
                        {'image': source_path2},
                        {'text': prompt},
                    ])
                    response0, history0 = self.model.chat(
                        self.tokenizer,
                        query=query,
                        history=None
                    )
                    self.logger.info(
                        f"Attempt {attempt + 1} response: {response0}")
                elif self.model_name == "Qwen/Qwen2.5-VL-32B-Instruct":
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "image": image_path,
                                    "resized_height": 512,
                                    "resized_width": 512,
                                },
                                {
                                    "type": "image",
                                    "image": source_path1,
                                    "resized_height": 512,
                                    "resized_width": 512,
                                },
                                {
                                    "type": "image",
                                    "image": source_path2,
                                    "resized_height": 512,
                                    "resized_width": 512,
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ]

                    # Preparation for inference
                    text = self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    image_inputs, video_inputs = process_vision_info(messages)
                    inputs = self.processor(
                        text=[text],
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt",
                    )
                    inputs = inputs.to("cuda")

                    # Inference: Generation of the output
                    generated_ids = self.model.generate(
                        **inputs, max_new_tokens=self.config["generation"]["max_new_tokens"])
                    generated_ids_trimmed = [
                        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                    ]
                    response0 = self.processor.batch_decode(
                        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )[0]
                else:
                    # Load and process image for other models
                    image = self.processor(
                        images=image_path,
                        return_tensors="pt"
                    ).to(self.device)

                    inputs = self.processor(
                        text=prompt,
                        images=image,
                        return_tensors="pt"
                    ).to(self.device)

                    # Generate evaluation
                    with torch.no_grad():
                        outputs = self.model.generate(
                            **inputs,
                            max_new_tokens=self.config["generation"]["max_new_tokens"],
                            temperature=self.config["generation"]["temperature"],
                            do_sample=self.config["generation"]["do_sample"]
                        )
                    response0 = self.processor.decode(
                        outputs[0], skip_special_tokens=True)
                self.logger.info(
                    f"Attempt {attempt + 1} response: {response0}")

                # Analyze and verify the response
                result = self._parse_response(response0)
                if result is not None:
                    return result
                # if not valid response, retry
                if attempt < self.max_retries - 1:
                    self.logger.warning(
                        f"Retry {attempt + 1}: Invalid response format, retrying...")
                    continue

                # if not valid response, return default result
                self.logger.error(
                    f"All attempts failed to get valid response for {image_path}")
                self.failed_images.append(image_path)
                return {
                    **{metric: 0 for metric in self.metrics},
                    "detailed_analysis": f"Failed to get valid response after {self.max_retries} attempts: {response0}"
                }
            except Exception as e:
                self.logger.error(f"Error in attempt {attempt + 1}: {str(e)}")
                if attempt == self.max_retries - 1:
                    return {
                        **{metric: 0 for metric in self.metrics},
                        "detailed_analysis": f"Error after {self.max_retries} attempts: {str(e)}"
                    }

        return result

    def evaluate_batch(
        self,
        image_dir: str,
        source_dir1: str, 
        source_dir2: str
    ) -> Dict:
        """
        Evaluate all stitched images in a directory.
        
        Args:
            image_dir: Directory containing stitched images
            source_dir1: Directory containing source images
            source_dir2: Directory containing source images
        Returns:
            Dict: Batch evaluation results
        """
        image_dir = Path(image_dir)
        results = []

        image_patterns = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff']
        image_files = []
        for pattern in image_patterns:
            image_files.extend(image_dir.glob(pattern))

        self.logger.info(f"Found {len(image_files)} images!")
        # Process each image
        for img_path in image_files:
            try:
                source_img1_path = os.path.join(source_dir1, img_path.name)
                source_img2_path = os.path.join(source_dir2, img_path.name)
                result = self.evaluate_single(
                    str(img_path),
                    str(source_img1_path),
                    str(source_img2_path)
                )
                result["image_path"] = str(img_path)
                result["source_path1"] = str(source_img1_path)
                result["source_path2"] = str(source_img2_path)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Error processing {img_path}: {str(e)}")

        self.logger.info(
            f"Failed {len(self.failed_images)} images: {self.failed_images}")
        # Calculate average scores

        avg_scores = {
            metric: sum(r[metric] for r in results) / len(results)
            for metric in self.metrics
        }

        avg_scores_valid = {
            metric: sum(r[metric] for r in results) /
            (len(results) - len(self.failed_images))
            for metric in self.metrics
        }

        self.logger.info(f"Average scores: {avg_scores}")
        self.logger.info(f"Average scores valid: {avg_scores_valid}")

        avg_scores_total = {
            metric: sum(r[metric] for r in results) / self.total
            for metric in self.metrics
        }
        avg_scores_total_valid = {
            metric: sum(r[metric] for r in results) /
            (self.total - len(self.failed_images))
            for metric in self.metrics
        }
        self.logger.info(f"Average scores total: {avg_scores_total}")
        self.logger.info(
            f"Average scores total valid: {avg_scores_total_valid}")

        return {
            "individual_results": results,
            "average_scores": avg_scores,
            "average_scores_total": avg_scores_total,
        }

    def compare_images(
        self, image_path1: str, image_path2: str,
        source_path1: str, source_path2: str
    ) -> Dict:
        """
        Compare the stitching quality of two images.
        
        Args:
            image_path1: Path to first method
            image_path2: Path to second method
            source_path1: Path to the first original source images used for stitching
            source_path2: Path to the second original source images used for stitching
            
        Returns:
            Dict: Comparison results with scores and analysis
        """
        self.logger.info(f"Comparing images: {image_path1} vs {image_path2}")

        for attempt in range(self.max_retries):

            try:
                # Generate prompt
                prompt = self._generate_prompt("comparison")

                # Model-specific processing
                if self.model_name == "Qwen/Qwen-VL-Chat":
                    query = self.tokenizer.from_list_format([
                        {'image': image_path1},
                        {'image': image_path2},
                        {'image': source_path1},
                        {'image': source_path2},
                        {'text': prompt},
                    ])
                    response0, history0 = self.model.chat(
                        self.tokenizer,
                        query=query,
                        history=None
                    )
                    self.logger.info(response0)
                elif self.model_name == "Qwen/Qwen2.5-VL-32B-Instruct":
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "image": image_path1,
                                    "resized_height": 512,
                                    "resized_width": 512,
                                },
                                {
                                    "type": "image",
                                    "image": image_path2,
                                    "resized_height": 512,
                                    "resized_width": 512,
                                },
                                {
                                    "type": "image",
                                    "image": source_path1,
                                    "resized_height": 512,
                                    "resized_width": 512,
                                },
                                {
                                    "type": "image",
                                    "image": source_path2,
                                    "resized_height": 512,
                                    "resized_width": 512,
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ]

                    # Preparation for inference
                    text = self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    image_inputs, video_inputs = process_vision_info(messages)
                    inputs = self.processor(
                        text=[text],
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt",
                    )
                    inputs = inputs.to("cuda")

                    # Inference: Generation of the output
                    generated_ids = self.model.generate(
                        **inputs, max_new_tokens=self.config["generation"]["max_new_tokens"])
                    generated_ids_trimmed = [
                        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                    ]
                    response0 = self.processor.batch_decode(
                        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )[0]
                else:
                    # Load and process image for other models
                    image1 = self.processor(
                        images=image_path1,
                        return_tensors="pt"
                    ).to(self.device)

                    image2 = self.processor(
                        images=image_path2,
                        return_tensors="pt"
                    ).to(self.device)

                    inputs = self.processor(
                        text=prompt,
                        images=[image1, image2],
                        return_tensors="pt"
                    ).to(self.device)

                    # Generate evaluation
                    with torch.no_grad():
                        outputs = self.model.generate(
                            **inputs,
                            max_new_tokens=self.config["generation"]["max_new_tokens"],
                            temperature=self.config["generation"]["temperature"],
                            do_sample=self.config["generation"]["do_sample"]
                        )
                    response0 = self.processor.decode(
                        outputs[0], skip_special_tokens=True)

                self.logger.info(
                    f"Attempt {attempt + 1} response: {response0}")

                # Analyze and verify the response
                result = self._parse_response(response0, "comparison")
                if result is not None:
                    return result

                # if not valid response, retry
                if attempt < self.max_retries - 1:
                    self.logger.warning(
                        f"Retry {attempt + 1}: Invalid response format, retrying...")
                    continue

                # if not valid response, return default result
                self.logger.error(
                    f"All attempts failed to get valid response for {image_path1} vs  {image_path2}")

                self.failed_images.append(image_path1)
                result["comparison_analysis"] = f"Failed to get valid response after {self.max_retries} attempts: {response0}"

            except Exception as e:
                self.logger.error(f"Error comparing images: {str(e)}")
                result["comparison_analysis"] = f"Error: {str(e)}"

        return result

    def compare_directories_common(
        self,
        dir_path1: str,
        dir_path2: str,
        source_dir1: str,
        source_dir2: str
    ) -> Dict:
        """
        Compare all matching images between two directories.
        
        Args:
            dir_path1: Path to first directory
            dir_path2: Path to second directory
            source_dir1: Directory containing source images
            source_dir2: Directory containing source images
            
        Returns:
            Dict: Batch comparison results
        """
        dir_path1 = Path(dir_path1)
        dir_path2 = Path(dir_path2)
        self.logger.info(f"Comparing directories: {dir_path1} vs {dir_path2}")

        # Get matching image pairs
        image_patterns = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff']
        image_files1 = []
        image_files2 = []
        for pattern in image_patterns:
            image_files1.extend(dir_path1.glob(pattern))
            image_files2.extend(dir_path2.glob(pattern))

        self.logger.info(f"Found {len(image_files1)} images! in directory 1")
        self.logger.info(f"Found {len(image_files2)} images directory 2")

        images1 = set(f.stem for f in image_files1)
        images2 = set(f.stem for f in image_files2)
        common_images = images1.intersection(images2)

        if not common_images:
            self.logger.error("No matching image pairs found")
            return {"error": "No matching image pairs found"}

        results = []
        avg_scores1 = {metric: 0.0 for metric in self.metrics}
        avg_scores2 = {metric: 0.0 for metric in self.metrics}

        # Compare each pair of images
        for img_name in common_images:
            img1_path = next(dir_path1.glob(f"{img_name}.*"))
            img2_path = next(dir_path2.glob(f"{img_name}.*"))

            try:
                source_img1_path = os.path.join(source_dir1, img1_path.name)
                source_img2_path = os.path.join(source_dir2, img1_path.name)
                # Compare individual pair
                result = self.compare_images(
                    str(img1_path),
                    str(img2_path),
                    str(source_img1_path),
                    str(source_img2_path)
                )

                # Update average scores
                for metric in self.metrics:
                    avg_scores1[metric] += result["image1_scores"][metric]
                    avg_scores2[metric] += result["image2_scores"][metric]

                results.append({
                    "image_name": img_name,
                    **result
                })

            except Exception as e:
                self.logger.error(f"Error comparing {img_name}: {str(e)}")
                continue

        # Calculate averages
        n = len(results)
        if n > 0:
            for metric in self.metrics:
                avg_scores1[metric] /= n
                avg_scores2[metric] /= n

        return {
            "individual_comparisons": results,
            "average_scores": {
                "directory1": avg_scores1,
                "directory2": avg_scores2
            },
            "summary": {
                "total_pairs": n,
                "directory1": str(dir_path1),
                "directory2": str(dir_path2)
            }
        }

    def compare_directories(
        self,
        dir_path1: str,
        dir_path2: str,
        source_dir1: str,
        source_dir2: str
    ) -> Dict:
        """
        Compare all images in dir_path1 with matching images in dir_path2 based on source input images.
        If an image from dir_path1 doesn't exist in dir_path2, scores for dir_path2 will be 0.
        
        Args:
            dir_path1: Path to first directory (reference)
            dir_path2: Path to second directory
            source_dir1: Directory containing source images
            source_dir2: Directory containing source images
            
        Returns:
            Dict: Batch comparison results
        """
        dir_path1 = Path(dir_path1)
        dir_path2 = Path(dir_path2)
        self.logger.info(f"Comparing directories: {dir_path1} vs {dir_path2}")

        # Get matching image pairs
        image_patterns = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff']
        image_files1 = []
        image_files2 = []
        for pattern in image_patterns:
            image_files1.extend(dir_path1.glob(pattern))
            image_files2.extend(dir_path2.glob(pattern))

        self.logger.info(f"Found {len(image_files1)} images in directory 1")
        self.logger.info(f"Found {len(image_files2)} images in directory 2")

        if len(image_files1) < len(image_files2):
            raise ValueError(
                "Found more images in directory 2, please put the directory with more images in directory 1!")

        images1 = set(f.stem for f in image_files1)
        images2 = set(f.stem for f in image_files2)
        common_images = images1.intersection(images2)
        self.logger.info(f"Found {len(common_images)} images in common")

        if not common_images:
            self.logger.error("No matching image pairs found")
            return {"error": "No matching image pairs found"}

        results = []
        common = 0
        avg_scores1 = {metric: 0.0 for metric in self.metrics}
        avg_scores2 = {metric: 0.0 for metric in self.metrics}
        avg_scores_com1 = {metric: 0.0 for metric in self.metrics}
        avg_scores_com2 = {metric: 0.0 for metric in self.metrics}

        # Compare each image from dir_path1
        for img1_path in image_files1:
            try:
                # Check if corresponding image exists in dir_path2
                img2_path = next(dir_path2.glob(f"{img1_path.stem}.*"), None)
                source_img1_path = os.path.join(source_dir1, img1_path.name)
                source_img2_path = os.path.join(source_dir2, img1_path.name)

                if img2_path:

                    # Compare if matching image exists
                    result = self.compare_images(
                        str(img1_path),
                        str(img2_path),
                        str(source_img1_path),
                        str(source_img2_path)
                    )
                    common += 1
                    result_com = result

                else:
                    # Create result with zeros for dir_path2 if no matching image
                    self.logger.warning(
                        f"No matching image found in {dir_path2} for {img1_path.name}")
                    result = {
                        "image1_scores": self.evaluate_single(
                            str(img1_path),
                            str(source_img1_path),
                            str(source_img2_path)
                            ),
                        "image2_scores": {metric: 0 for metric in self.metrics},
                        "comparison_analysis": f"No matching image found in {dir_path2}"
                    }
                    result_com = {
                        "image1_scores": {metric: 0 for metric in self.metrics},
                        "image2_scores": {metric: 0 for metric in self.metrics},
                        "comparison_analysis": f"No matching image found in {dir_path2}"
                    }

                # Update average scores
                for metric in self.metrics:
                    avg_scores1[metric] += result["image1_scores"][metric]
                    avg_scores2[metric] += result["image2_scores"][metric]
                    avg_scores_com1[metric] += result_com["image1_scores"][metric]
                    avg_scores_com2[metric] += result_com["image2_scores"][metric]

                results.append({
                    "image_name": img1_path.stem,
                    **result
                })

            except Exception as e:
                self.logger.error(
                    f"Error comparing {img1_path.name}: {str(e)}")
                continue
        self.logger.info(
            f"Failed {len(self.failed_images)} images: {self.failed_images}")

        # Calculate averages
        n = len(results)
        for metric in self.metrics:
            if n > 0:
                avg_scores1[metric] /= n
                avg_scores2[metric] /= n
            if common > 0:
                avg_scores_com1[metric] /= common
                avg_scores_com2[metric] /= common

        return {
            "individual_comparisons": results,
            "average_scores": {
                "directory1": avg_scores1,
                "directory2": avg_scores2
            },
            "average_scores_com": {
                "directory1": avg_scores_com1,
                "directory2": avg_scores_com2
            },
            "summary": {
                "total_pairs": n,
                "common_pairs": common,
                "directory1": str(dir_path1),
                "directory2": str(dir_path2)
            }
        }
