# StyleMM: Stylized 3D Morphable Face Model via Text-Driven Aligned Image Translation (PG 2025 Journal Track)

### [PG2025] Official repository of EAS of StyleMM [[Project Page](https://kwanyun.github.io/stylemm_page/)] 
<img width="1793" height="656" alt="i2i_comp" src="https://github.com/user-attachments/assets/9b018b75-babc-40d6-a180-7b28e4286729" />

#### This repository is code for EAS, not full Pipeline. Code for full pipeline is [StyleMM Code](https://github.com/minewet/StyleMM)


### Getting Started
* install dependency
```bash
bash set.sh
```
* Download the EAM weights and images below. Run inference from the repository root. Place `params_10k.pth` in `face_fixed/` and preserve the image paths relative to that directory.
  
#### [EAM Weight and Realistic Facial Images](https://drive.google.com/file/d/1Y5vc1yGKbyiX4NblQzGwYSjsR18htBsR/view?usp=drive_link)


### Run inference

The script selects the first `--num_styles` entries in the style prompt mapping and writes PNGs to `output_test/<style_key>/`.
```bash
python inference.py --num_styles 3
```
With `--num_styles 3`, the script selects the first three entries in `style_prompts`, in the order defined in [align_utils.py](align_utils.py).

#### To change style, check align_utils.py


<img width="1024" height="529" alt="EAS_rev" src="https://github.com/user-attachments/assets/ce99ef6f-de36-42e7-bb97-8c35a2e64b3b" />



### Acknowledgments
our codes were based on Diffusers library, ControlNet, and SDXL.

### If found EAS or StyleMM useful for your research, please cite our paper:
```
@article{lee2025stylemm,
  title={StyleMM: Stylized 3D Morphable Face Model via Text-Driven Aligned Image Translation},
  author={Lee, Seungmi and Yun, Kwan and Noh, Junyong},
  journal={Computer Graphics Forum},
  year={2025},
  doi={10.1111/cgf.70234}
}
```


