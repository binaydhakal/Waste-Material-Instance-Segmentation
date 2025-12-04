import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

import torchvision.transforms.functional as F
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

from PIL import Image
import gradio as gr


# -----------------------------
# CONFIG
# -----------------------------
WEIGHTS_PATH = "maskrcnn_best_val_loss.pth"  # <- change if your file name is different

# objects/background + 3 classes (container, metal, plastic)
NUM_CLASSES = 1 + 3

CLASS_NAMES = {
    0: "objects",
    1: "container",
    2: "metal",
    3: "plastic"
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# MODEL LOADING
# -----------------------------
def get_model(weights_path: str, device: torch.device):
    # base pretrained model
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")

    # replace box head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

    # replace mask head
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, NUM_CLASSES)

    # load trained weights
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)

    model.class_names = CLASS_NAMES
    model.to(device)
    model.eval()
    return model


model = get_model(WEIGHTS_PATH, device)


# -----------------------------
# INFERENCE FUNCTION
# -----------------------------
def segment_image(image: Image.Image):
    """
    Gradio callback:
    - image: PIL image
    - returns: numpy image (H, W, 3) with predictions drawn
    """

    # to tensor in [0, 1]
    img_tensor = F.to_tensor(image)

    # keep a copy (unnormalized) for visualization
    vis_img = (img_tensor * 255).byte()

    # normalize for the model
    img_norm = F.normalize(img_tensor, IMAGENET_MEAN, IMAGENET_STD)
    img_norm = img_norm.to(device)

    with torch.no_grad():
        pred = model([img_norm])[0]

    scores = pred["scores"].cpu()
    keep = scores >= 0.5

    if keep.sum() == 0:
        # no detections above threshold -> just return original image
        return image

    boxes = pred["boxes"][keep].cpu()
    masks = (pred["masks"][keep, 0] > 0.5).cpu()
    labels = pred["labels"][keep].cpu().tolist()
    label_names = [CLASS_NAMES.get(l, f"id={l}") for l in labels]

    # draw masks
    if masks.numel() > 0:
        vis_img = draw_segmentation_masks(vis_img, masks, alpha=0.4)

    # draw boxes + labels
    vis_img = draw_bounding_boxes(vis_img, boxes, labels=label_names, width=2)

    # convert C×H×W -> H×W×C numpy for Gradio
    vis_img = vis_img.permute(1, 2, 0).numpy()

    return vis_img


# -----------------------------
# GRADIO APP
# -----------------------------
demo = gr.Interface(
    fn=segment_image,
    inputs=gr.Image(type="pil", label="Upload an image"),
    outputs=gr.Image(type="numpy", label="Segmented output"),
    title="Mask R-CNN: Container / Metal / Plastic",
    description="Upload an image to see instance segmentation results from the fine-tuned Mask R-CNN model."
)

demo.launch()