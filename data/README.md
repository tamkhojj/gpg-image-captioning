# Dataset Download & Setup Instructions

The `data/` folders are intentionally left empty. Download MS-COCO 2017 and Flickr30k and configure their paths in `configs/datasets.yaml` or `.env`.

## 1. MS-COCO 2017 (`val2017`)
- Source: https://cocodataset.org/#download (DOI: `10.1007/978-3-319-10602-1_48`)
- Extract `val2017.zip` -> `data/coco/val2017/`
- Place `captions_val2017.json` -> `data/coco/annotations/captions_val2017.json`

## 2. Flickr30k
- Source: https://shannon.cs.illinois.edu/DenotationGraph/ (DOI: `10.1162/tacl_a_00166`)
- Place images -> `data/flickr30k/Images/`
- Place `captions.txt` -> `data/flickr30k/captions.txt`
