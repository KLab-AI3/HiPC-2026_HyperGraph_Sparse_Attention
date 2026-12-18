# ImageNet

Prepare a local validation split from [ImageNet](https://www.image-net.org/download.php). The repository includes [the loader](loader.py) and two small format templates. Images and validation labels must be supplied separately.

| Input for `--data` | Class assignment |
| --- | --- |
| A folder with one subdirectory per class | The loader sorts the directory names when every class is present. Verify that order against the classifier. |
| A subset of class directories | Pass `--class-map` with a JSON object mapping each directory name to its original zero-based class ID. See [the mapping template](class_to_idx.example.json). |
| A CSV manifest | Each record contains an image path and a zero-based class ID. Relative paths resolve from the CSV directory. See [the manifest template](manifest.example.csv). |

Use a CSV for a flat validation folder. In directory mode the loader accepts JPEG, PNG and WebP. Every ID must fall within the classifier output range. Pass a class map whenever the sorted order differs from the training convention.

The transform applies EXIF orientation, converts to RGB, resizes the short side to the nearest integer to `size / crop_pct` with bicubic interpolation, then center-crops to the requested square. The default crop fraction is 0.875. After division by 255 the channel means are 0.485, 0.456, 0.406 and standard deviations are 0.229, 0.224, 0.225. Confirm preprocessing against the trained weights.

The offline fixture is a synthetic grid with no label. Real images and labels stay out of version control. The package name is `hipc_imagenet`. See [evaluation instructions](../../docs/models.md#evaluate-local-checkpoints).
