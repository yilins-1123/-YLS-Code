# 02_Computer Vision, Deep Learning and Multimodal AI for Urban Perception

## Streetscape Heterogeneity in Macao's Cultural Landscape

This project studies how human and multimodal model ratings differ across Macao streetscapes. It combines locally annotated street-view images, VGG-based perceptual scoring, semantic segmentation and colour features with statistical analysis of the built environment.

| Directory | Contents |
| --- | --- |
| local_vgg_scoring | Six-output VGG training code and checkpoint, aggregated survey scores, and 470 locally rated images with train, validation and test labels. |
| global_vgg_scoring | Six dimension-specific VGG checkpoints for global scoring. |
| image_features | Colour and image preprocessing scripts, plus DeepLabV3+ code, attribution and a MobileNet / Cityscapes checkpoint. |
| llm_scoring | Five supplied model-scoring CSVs and a Qwen API example. The supplied Doubao and Gemini CSVs are byte-identical. Verify their provenance before treating them as independent results. |
| data_analysis | Analysis table and scripts for preprocessing, correlations, VIF and XGBoost with SHAP. |

## Reproduction notes

- Install Git LFS and run `git lfs pull` to retrieve the large VGG checkpoints after cloning.
- For local VGG training, install PyTorch, torchvision, pandas, NumPy, Pillow, tqdm and matplotlib, then run `python local_vgg_scoring/vgg.py`. The labelled splits contain 329 training, 47 validation and 94 test images. Pretrained VGG16 weights may download on first use.
- For semantic segmentation, follow the instructions in the DeepLabV3+ folder. Use the Cityscapes MobileNet checkpoint with `predict.py` and point `--input` to a labelled split's images folder.
- The Qwen example requires aiohttp, `DASHSCOPE_API_KEY` and `MACAO_SCORING_IMAGE_DIR`. Running it sends the selected images to the configured model endpoint.
- Some analysis scripts use original input filenames or intermediate datasets. Use `data_analysis/all_data.csv` as the supplied analysis table and review the input paths before rerunning individual scripts. The full street-view collection and raw survey responses are outside the scope of this package.
