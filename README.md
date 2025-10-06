<h2 align="center">Unsupervised Deep Image Stitching for Remote Sensing: Aligning Features Across Large-Scale Geometric Distortions</h2>
<p align="center">
    <!-- <a href="https://github.com/yyywxk/RT-UDRSIS/blob/main/LICENSE">
        <img alt="license" src="https://img.shields.io/badge/LICENSE-Apache%202.0-blue">
    </a> -->
    <a href="https://github.com/yyywxk/RT-UDRSIS/blob/main/LICENSE">
        <img alt="license" src="https://img.shields.io/github/license/yyywxk/RT-UDRSIS">
    </a>
    <a href="https://github.com/yyywxk/RT-UDRSIS/pulls">
        <img alt="prs" src="https://img.shields.io/github/issues-pr/yyywxk/RT-UDRSIS">
    </a>
    <a href="https://github.com/yyywxk/RT-UDRSIS/issues">
        <img alt="issues" src="https://img.shields.io/github/issues/yyywxk/RT-UDRSIS?color=pink">
    </a>
    <a href="https://github.com/yyywxk/RT-UDRSIS">
        <img alt="issues" src="https://img.shields.io/github/stars/yyywxk/RT-UDRSIS">
    </a>
    <a href="mailto: qiulinwei@buaa.edu.cn">
        <img alt="emal" src="https://img.shields.io/badge/contact_me-email-yellow">
    </a>
</p>

<p align="center">Linwei Qiu<sup>1,2</sup>, Fengying Xie<sup>1,2</sup>, Chang Liu<sup>3</sup>,  Xiaoling Che,<sup>4</sup>, Zhenwei Shi<sup>2</sup></p>
<p align="center"><sup>1</sup> Tianmushan Laboratory, Beihang 
University, Hangzhou, China</p>
<p align="center"><sup>2</sup> Department of Aerospace Intelligence Science and Technology, School of Astronautics, Beihang University, Beijing, China</p>
<p align="center"><sup>3</sup> Aerospace Information Research Institute,
Chinese Academy of Sciences, Beijing, China.</p>
<p align="center"><sup>4</sup>  DFH Satellite Co., Ltd., Beijing, China.</p>


<details>
<summary>Fig</summary>
<img src=./assets/fig-RTW.png border=0 width=800>
</details>

<details>
<summary>Fig</summary>
<img src=./assets/fig-SI.png border=0 width=800>
</details>

## Introduction

This is the PyTorch implementation of the paper ([Radiation-Tolerant Unsupervised Deep Image Stitching for Remote Sensing](https://ieeexplore.ieee.org/document/11146793) [TGRS 2025]).


## Requirements

- Packages
  
  The code was tested with Anaconda and Python 3.10.13. The Anaconda environment is:
  
  - pytorch = 2.1.1
  - torchvision = 0.16.1
  - cudatoolkit = 11.8
  - tensorboard = 2.17.0
  - tensorboardX = 2.6.2.2
  - opencv-python = 4.9.0.80
  - numpy = 1.26.4
  - pillow = 10.3.0

Install dependencies:

- For PyTorch dependency, see [pytorch.org](https://pytorch.org/) for more details.
- For custom dependencies:
  
  ```bash
  conda install tensorboard tensorboardx
  pip install tqdm opencv-python thop scikit-image lpips scipy

  % For radiation-tolerant warping
  pip install causal-conv1d==1.1.1
  pip install mamba-ssm==1.1.3.post1

  % For seamless inpainting and MLLM-based metrics
  pip install diffusers
  pip install transformers qwen_vl_utils modelscope
  pip install accelerate
  ```
- We implement this work with Ubuntu 18.04, NVIDIA Tesla V100, and CUDA11.8.
- For Mamba, if you have any questions in installing it, please refer to my blogs [【Linux / Windows 下 Mamba / Vim / Vmamba 安装教程】](https://blog.csdn.net/yyywxk/article/details/146997657).
- For diffusion model, `diffusers` is needed. Please refer to the official documentation for installation. If you have difficulties in running `diffusers` in China, please refer to my blogs [【问题1】](https://blog.csdn.net/yyywxk/article/details/146262681),[【问题2】](https://blog.csdn.net/yyywxk/article/details/140323232).
- For metrics, [Qwen2.5-VL](https://www.modelscope.cn/models/Qwen/Qwen2.5-VL-32B-Instruct) is needed. Please refer to its documentation for installation. If you have difficulties in running `Qwen2.5-VL` in China, please refer to my blogs [【问题汇总】](https://blog.csdn.net/yyywxk/article/details/147217312).


## Datasets

- Put data in `../dataset` folder or  configure your dataset path in the `my_path` function of  `dataloaders/__inint__.py`.
- These codes support the **UDIS-D** ([Unsupervised Deep Image Stitching: Reconstructing Stitched Features to Images](http://arxiv.org/abs/2106.12859) [TIP 2021]). You can download it at [Google Drive](https://drive.google.com/drive/folders/1kC7KAULd5mZsqaWnY3-rSbQLaZ7LujTY?usp=sharing) or [Baidu Cloud](https://pan.baidu.com/s/13KZ29e487datgtMgmb9laQ) (Extraction code: 1234).
- For UDIS, it is needed to download the [**WarpedCOCO**](https://pan.baidu.com/s/1MVn1VFs_6-9dNRVnG684og) (Baidu Cloud Extraction Code: 1234) dataset for pre-training.
- The details of the dataset **UDAIS-D** (Unsupervised Deep Stitching of Aerial Images Dataset) can be found in our paper ([Unsupervised Deep Image Stitching for Remote Sensing: Aligning Features Across Large-Scale Geometric Distortions](https://ieeexplore.ieee.org/document/11164964) [JSTARS 2025]). You can download it at [Baidu Cloud](https://pan.baidu.com/s/1U0Bw7DZGM5J8mAK8mwsxFw?pwd=1234) (Extraction code: 1234).
- The details of the dataset **UDAIS-D+** can be found in our paper ([Radiation-Tolerant Unsupervised Deep Image Stitching for Remote Sensing](https://ieeexplore.ieee.org/document/11146793) [TGRS 2025]). You can download it at [Baidu Cloud](https://pan.baidu.com/s/1cXSOosWZbIg9CSu_iRmSyw?pwd=1234) (Extraction code: 1234).

## Radiation-Tolerant Warping

For input arguments: (see full input arguments via `python train_align.py --help` or `python test_align.py --help`):

### Model Training

Follow steps below to train your model:

**Step 0:  Training on UDIS-D**

Firtst, you need to train the model on the **UDIS-D** dataset by running the following command:

```bash
CUDA_VISIBLE_DEVICES=0 python train_align.py --dataset UDIS-D --model UDRSIS2 --epochs 100 -b 4 --loss-type UDRSIS2 --freq_record 600 --height 512 --width 512 --run_path ./run_align/ --lam_lp1 3.0 --lam_lp2 1.0 --lam_grid 10 --lr 1e-4 --lam_edge 0.1
```

Note: `--model` using `UDRSIS2` denotes our RT-UDRSIS model.

**Step 1: Unsupervised training on UDAIS-D+**

Then, you can train your model on the **UDAIS-D+** dataset with the following command:

```bash
CUDA_VISIBLE_DEVICES=0 python train_align.py --dataset UDAIS-D+ --model UDRSIS2 --epochs 200 -b 4 --loss-type UDRSIS2 --freq_record 600 --height 512 --width 512 --run_path ./run_align/ --lam_lp1 3.0 --lam_lp2 1.0 --lam_grid 10 --lr 1e-4 --resume ./run_align/UDIS-D/UDRSIS2/experiment_0/epoch100_model.pth --ft --freq_save 40 --lam_edge 0.1
```

Note: You can change the dataset from **UDIS-D**  to **UDAIS-D** or **UDAIS-D+** by changing the `--dataset` argument. `--resume` is the path to the pre-trained model on UDIS-D.

### Model Testing

**Step 2: Evaluating the alignment results**

Using the trained model, you can evaluate the alignment results with the following command in the `test` mode:

```bash
CUDA_VISIBLE_DEVICES=0 python test_align.py --dataset UDAIS-D+ --model UDRSIS2 --height 512 --width 512 --mode test --model_path ./run_align/UDAIS-D+/UDRSIS2/experiment_1/epoch200_model.pth
```

**Step 3: Generate the warped images and corresponding masks for UDIS-D**

Using the trained model, you can generate the warped images and corresponding masks for training and testing sets with the following command in the `test_output` mode:

```bash
CUDA_VISIBLE_DEVICES=0 python test_align.py --dataset UDAIS-D+ --model UDRSIS2 --height 512 --width 512 --mode test_output --model_path ./run_align/UDAIS-D+/UDRSIS2/experiment_1/epoch200_model.pth --save_path ./Warp/UDAIS-D+/UDRSIS2/align/training/ --get_warp_path training

CUDA_VISIBLE_DEVICES=0 python test_align.py --dataset UDAIS-D+ --model UDRSIS2 --height 512 --width 512 --mode test_output --model_path ./run_align/UDAIS-D+/UDRSIS2/experiment_1/epoch200_model.pth --save_path ./Warp/UDAIS-D+/UDRSIS2/align/testing/ --get_warp_path testing
```

### Inference

**Step 4: Generate the warped images and corresponding masks for custom datasets**

Using the trained model, you can generate the warped images and corresponding masks for custom datasets with the following command in the `test_other` mode:

```bash
CUDA_VISIBLE_DEVICES=0 python test_align.py --dataset UDAIS-D --model UDRSIS --height 512 --width 512 --mode test_other --model_path ./run_align/UDAIS-D+/UDRSIS2/experiment_1/epoch200_model.pth --save_path {your_save_path} --input_path {your_custom_dataset_path}
```

Note: 
1. You can finetune the UDRSIS model on the single image by adding `--ft` to the command. 
2. The `--save_path` is the path to save the warped images and corresponding masks. 
3. The `--input_path` is the path to the custom dataset.
4. Make sure to put your custom data files as the following structure:
   
   ```
   input_path
   ├── input1
   |   ├── 001.png
   │   ├── 002.png
   │   ├── 003.png
   │   ├── 004.png
   │   ├── ...
   |
   ├── input2
   |   ├── 001.png
   │   ├── 002.png
   │   ├── 003.png
   │   ├── 004.png
   |   ├── ...
   ```

## Seamless Inpainting

- Our seamless inpainting module is implemented in the `./Dif` folder. All settings are in `./Dif/config.py`.
- The seamless inpainting module requires the aligned images. You can generate the aligned images for UDAIS-D+ with above-mentioned Step 0, 1, and 3.

### Data Preparation
**Step 5: Data Preparation on Training Set**

Using the aligned images, you can prepare the data for training with the following command:

```bash
python self_supervised_prepare.py
```
Note:
1. Data preparation is only implemented on the training set of UDAIS-D+. This script is in the base path (**NOT** in the `./Dif` folder).
2. You can change the data path by changing the `output_base_dir` in `self_supervised_prepare.py`. This path should be the same as the `dataset_dir` in `./Dif/config.py`.

### Unsupervised LoRA Training

**Step 6: Unsupervised LoRA Training on the prepared Dataset**

Using the prepared images, you can finetune the diffusion model with the following command:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py
```
Note: You should change the base directory to `./Dif` folder. Training settings are in `./Dif/config.py`.

### Inference

**Step 7: Generating the finally stitched results for UDAIS-D+**

Using the trained model, you can generate the finally stitched results for training and testing sets with the following command in the `test_output` mode:

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py
```
Note: 
1. The `--warp_dir` is the path to put the warped images and corresponding masks. 
2. The `--checkpoint` is the path to the trained model.
3. The `--output_dir` is the path to save the finally stitched results.
4. The `--input_dir` is the path to put the original images. 
5. Other settings are in `./Dif/config.py`.

### Metrics
**Step 8: Evaluating the finally stitched results by MLLM-based metrics**

<details>
<summary>Fig</summary>
<img src=./assets/fig-MLLM.png border=0 width=800>
</details>

In our paper, we use the MLLM-based metrics to evaluate the finally stitched results:   Remote Sensing Image Mosaic - Single-image Evaluation Assessment (RSIM-SEA) and  Remote Sensing Image Mosaic - Comparative Evaluation Assessment (RSIM-CEA). 

It includes the **seamline_visibility**, **geometric_accuracy**, **radiometric_consistency**, **feature_preservation**, **transformation_fidelity**, and **overall_quality**. 

Here, we use the Qwen2.5-VL-32B-Instruct model to evaluate the RSIM-SEA and RSIM-CEA. More information about Qwen2.5-VL-32B-Instruct, please refer to [[Qwen2.5-VL-32B-Instruct]](https://www.modelscope.cn/models/Qwen/Qwen2.5-VL-32B-Instruct). All codes about this step is in the `metrics/` folder.

#### Requirements
The code of Qwen2.5-VL has been in the latest Hugging face transformers:

```bash
pip install git+https://github.com/huggingface/transformers accelerate
```

#### Usage

To evaluate the finally stitched results, you can use the following command (make sure in the `metrics/` folder):

```bash
% For RSIM-SEA
CUDA_VISIBLE_DEVICES=0,1,2 python evaluate_stitches_w_inputs.py --result1 ../Final/UDAIS-D+/UDRSIS2-run0/fusion --input1 ../../../dataset/UDAIS-D+/testing/input1/ --input2 ../../../dataset/UDAIS-D+/testing/input2/ --model_save_path results/UDAIS-D+/UDRSIS2/ --total 4497

% For RSIM-CEA
CUDA_VISIBLE_DEVICES=0,1,2 python evaluate_stitches_w_inputs.py --result1 ../Final/UDAIS-D+/UDRSIS2-run0/fusion --result2 ../Final/UDAIS-D+/UDIS2/composition/ --input1 ../../../dataset/UDAIS-D+/testing/input1/ --input2 ../../../dataset/UDAIS-D+/testing/input2/ --model_save_path results/UDAIS-D+/UDRSIS2_UDIS2/ --total 4497
```
Note:
1. For RSIM-SEA, the `--result1` is the path to put the finally stitched results of one specific model. 
2. For RSIM-CEA, the `--result1` is the path to put the finally stitched results of one specific model. The `--result2` is the path to put the finally stitched results of the comparison model.
3. The `--model_save_path` is the path to save the results.
4. `--total` is the image number of the dataset.
5. `--input1` and `--input2` are the path to put the original images.
6. We used **three** NVIDIA V100 to deploy Qwen2.5-VL-32B-Instruct model, if your conditions do not meet, you can use the API way ([[Modelscope API-Inference]](https://www.modelscope.cn/docs/model-service/API-Inference/intro)) to call. For example, you can use the following command to call the Qwen2.5-VL-32B-Instruct model:

    ```python
    from openai import OpenAI

    client = OpenAI(
        api_key="<MODELSCOPE_SDK_TOKEN>", # ModelScope Token
        base_url="https://api-inference.modelscope.cn/v1"
    )

    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-VL-32B-Instruct", # ModleScope Model-Id
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://modelscope.oss-cn-beijing.aliyuncs.com/demo/images/bird-vl.jpg"}
                    },
                    {   "type": "text", 
                        "text": "Count the number of birds in the figure, including those that are only showing their heads. To ensure accuracy, first detect their key points, then give the total number."
                    },
                ],
            }
        ],
        stream=True
        )


    for chunk in response:
        print(chunk.choices[0].delta.content, end='', flush=True)
    ```
7. All settings are in `config.yaml`.


## Citation

If our work is useful for your research, please consider citing and staring our work:

```tex
@article{qiu2025radiation,
  author={Qiu, Linwei and Xie, Fengying and Liu, Chang and Che, Xiaoling and Shi, Zhenwei},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={Radiation-Tolerant Unsupervised Deep Image Stitching for Remote Sensing}, 
  year={2025},
  volume={63},
  pages={1-21},
  doi={10.1109/TGRS.2025.3605270}
}
```

## Questions

Please contact [qiulinwei@buaa.edu.cn](mailto:qiulinwei@buaa.edu.cn).

## Acknowledgement

[UDIS](https://github.com/nie-lang/UnsupervisedDeepImageStitching)

[UDIS2](https://github.com/nie-lang/UDIS2)

[UnsupDIS-pytorch](https://github.com/kail8/UnsupDIS-pytorch)

[pytorch_deep_stitching](https://github.com/yyywxk/pytorch_deep_stitching)

[UDRSIS](https://github.com/yyywxk/UDRSIS)

