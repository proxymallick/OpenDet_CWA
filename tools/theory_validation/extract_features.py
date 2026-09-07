#!/usr/bin/env python
"""Extract per-proposal logits / embeddings / features for theory validation.

Runs a trained OD-CWA (or OD) checkpoint over a registered dataset and dumps,
per proposal:

    logits     : (N, K+1) alpha-scaled cosine logits L_i      -> logit space
    embeddings : (N, ic_dim)  contrastive embeddings z_i      -> embedding space
    features   : (N, m)       RoI box-head features F(x)_i    -> feature space
    boxes      : (N, 4)       proposal boxes
    image_id   : (N,)
    gt_label   : (N,) matched GT class by IoU >= --iou-thr, -1 if unmatched

Use a known-class split (e.g. a VOC val registration) with --source known and
an unknown-class split (COCO non-VOC) with --source unknown. The two dumps are
then consumed by measure_geometry.py.

Example:
    python tools/theory_validation/extract_features.py \
        --config-file configs/faster_rcnn_R_50_FPN_3x_opendet.yaml \
        --weights output/faster_rcnn_R_50_FPN_3x_opendet/model_final.pth \
        --dataset voc_coco_2007_val --source known \
        --out geometry_known.pt

Requires detectron2 and the OpenDet dataset registrations (not needed by the
other theory_validation scripts or the unit tests).

For checkpoint-geometry measurement, pass ``--geometry-only``.  This keeps
only GT-matched proposals from the source-relevant label partition, omits the
large RoI feature tensors that ``measure_geometry.py`` does not consume, and
therefore makes full VOC/COCO extraction bounded by the labelled proposals
rather than by every RPN proposal.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())


def model_anchor_metadata(model):
    """Return the CWA anchors and mode from a supported OpenDet model."""
    owners = [model]
    roi_heads = getattr(model, "roi_heads", None)
    if roi_heads is not None:
        owners.append(getattr(roi_heads, "box_predictor", None))

    for owner in owners:
        anchor_loss = getattr(owner, "anchor_loss", None)
        if anchor_loss is not None and hasattr(anchor_loss, "anchors"):
            return {
                "anchors": anchor_loss.anchors.detach().cpu().clone(),
                "anchor_class_specific": bool(anchor_loss.class_specific),
            }
    return {"anchors": None, "anchor_class_specific": None}


def geometry_selection_mask(gt_label, source, num_classes):
    """Select the labelled proposals used by checkpoint geometry.

    Known geometry uses VOC labels ``0..K-1``.  Unknown-tail geometry uses
    only the held-out labels ``K`` and above from the mixed VOC/COCO split;
    unmatched/background proposals (``-1``) are irrelevant to both terms.
    """
    gt_label = torch.as_tensor(gt_label, dtype=torch.long)
    if source == "known":
        return (gt_label >= 0) & (gt_label < num_classes)
    if source == "unknown":
        return gt_label >= num_classes
    raise ValueError(f"unsupported source: {source}")


def record_matches_geometry_source(record, source, num_classes):
    """Whether an image has any annotation in the requested label partition."""
    labels = [annotation["category_id"]
              for annotation in record.get("annotations", [])]
    return bool(labels) and bool(
        geometry_selection_mask(labels, source, num_classes).any()
    )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-file", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--dataset", required=True, help="registered dataset name")
    p.add_argument("--source", choices=["known", "unknown"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iou-thr", type=float, default=0.5,
                   help="IoU threshold for matching proposals to GT boxes")
    p.add_argument("--start-image", type=int, default=0,
                   help="zero-based dataset offset (useful for resumable/smoke extraction)")
    p.add_argument("--max-images", type=int, default=-1)
    p.add_argument("--num-classes", type=int, default=20,
                   help="known-class count used to partition matched labels")
    p.add_argument(
        "--geometry-only", action="store_true",
        help="retain only source-relevant GT-matched logits and the known-set "
             "embeddings required by measure_geometry.py; omit bulky RoI "
             "features and proposal boxes",
    )
    p.add_argument("--opts", nargs=argparse.REMAINDER, default=[])
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()

    # lazy imports: detectron2 is only required here, not by the library/tests
    from detectron2.config import get_cfg
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import DatasetCatalog
    from detectron2.data.detection_utils import read_image
    from detectron2.data.transforms import ResizeShortestEdge
    from detectron2.modeling import build_model
    from detectron2.structures import Boxes, pairwise_iou
    from opendet2 import add_opendet_config, builtin  # noqa: F401 (registers data)

    cfg = get_cfg()
    add_opendet_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.MODEL.WEIGHTS = args.weights
    cfg.freeze()

    model = build_model(cfg)
    model.eval()
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    anchor_metadata = model_anchor_metadata(model)

    # hook the box predictor (OpenDetFastRCNNOutputLayers): captures
    # (scores, proposal_deltas, mlp_feat) and the cls features it receives
    captured = {}

    def hook_output_layers(module, inputs, output):
        feats = inputs[0]
        cls_x = feats[1] if isinstance(feats, tuple) else feats
        scores = output[0]
        mlp_feat = output[2] if isinstance(output, tuple) and len(output) > 2 else None
        if not args.geometry_only:
            captured["features"] = cls_x.detach().cpu()
        captured["logits"] = scores.detach().cpu()
        # Unknown-tail measurement consumes logits only.  Avoid transferring
        # and retaining embeddings for the much larger mixed VOC/COCO split.
        captured["embeddings"] = (
            mlp_feat.detach().cpu()
            if mlp_feat is not None and (not args.geometry_only or args.source == "known")
            else None
        )

    predictor = model.roi_heads.box_predictor
    predictor.register_forward_hook(hook_output_layers)

    # hook the roi heads to capture the proposals fed to the box head
    def hook_roi_heads(module, inputs, output):
        # StandardROIHeads.forward(images, features, proposals, ...)
        proposals = inputs[2] if len(inputs) > 2 else None
        if proposals:
            captured["proposal_boxes"] = proposals[0].proposal_boxes.tensor.detach().cpu()

    model.roi_heads.register_forward_hook(hook_roi_heads)

    dataset = DatasetCatalog.get(args.dataset)
    if args.start_image < 0:
        raise ValueError("--start-image must be non-negative")
    if args.start_image:
        dataset = dataset[args.start_image:]
    if args.geometry_only:
        original_count = len(dataset)
        dataset = [
            record for record in dataset
            if record_matches_geometry_source(
                record, args.source, args.num_classes
            )
        ]
        print(
            f"selected {len(dataset)}/{original_count} images containing "
            f"{args.source}-partition annotations"
        )
    if args.max_images > 0:
        dataset = dataset[: args.max_images]

    records = []
    retained_proposals = 0
    for idx, record in enumerate(dataset):
        image = read_image(record["file_name"], format="BGR")
        transform = ResizeShortestEdge(
            [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST], cfg.INPUT.MAX_SIZE_TEST
        ).get_transform(image)
        image = torch.as_tensor(transform.apply_image(image).transpose(2, 0, 1)).to(device)
        height, width = image.shape[1], image.shape[2]

        captured.clear()
        _ = model([{"image": image, "height": height, "width": width}])

        if "logits" not in captured:
            continue

        n = captured["logits"].shape[0]
        boxes = captured.get("proposal_boxes", torch.full((n, 4), float("nan")))

        # match proposals to GT boxes by IoU (known-source datasets only)
        gt_label = torch.full((n,), -1, dtype=torch.long)
        annos = record.get("annotations", [])
        if annos and boxes.numel() and boxes.shape[0] == n:
            from detectron2.structures import BoxMode

            # Predictor proposals are in resized-image coordinates. Convert each
            # annotation according to its declared mode, then apply the same
            # image transform before computing IoU.
            gt_boxes = np.asarray([
                BoxMode.convert(
                    a["bbox"], a.get("bbox_mode", BoxMode.XYWH_ABS), BoxMode.XYXY_ABS
                )
                for a in annos
            ], dtype=np.float32)
            gt_boxes = torch.as_tensor(
                transform.apply_box(gt_boxes), dtype=torch.float32
            )
            gt_cls = torch.tensor([a["category_id"] for a in annos], dtype=torch.long)
            ious = pairwise_iou(Boxes(boxes), Boxes(gt_boxes))
            max_iou, match = ious.max(dim=1)
            keep = max_iou >= args.iou_thr
            gt_label[keep] = gt_cls[match[keep]]

        keep = None
        if args.geometry_only:
            keep = geometry_selection_mask(gt_label, args.source, args.num_classes)
            if not keep.any():
                if (idx + 1) % 50 == 0:
                    print(f"processed {idx + 1}/{len(dataset)} images")
                continue

        logits = captured["logits"] if keep is None else captured["logits"][keep]
        embeddings = captured.get("embeddings")
        if embeddings is not None and keep is not None:
            embeddings = embeddings[keep]
        selected_gt = gt_label if keep is None else gt_label[keep]

        item = {
            "image_id": record.get("image_id", idx),
            "logits": logits,
            "embeddings": embeddings,
            "gt_label": selected_gt,
        }
        if not args.geometry_only:
            item["features"] = captured.get("features")
            item["boxes"] = boxes
        records.append(item)
        retained_proposals += int(logits.shape[0])
        if (idx + 1) % 50 == 0:
            print(f"processed {idx + 1}/{len(dataset)} images")

    out = {
        "source": args.source,
        "dataset": args.dataset,
        "config_file": args.config_file,
        "weights": args.weights,
        "start_image": args.start_image,
        "geometry_only": args.geometry_only,
        "num_classes": args.num_classes,
        # Save the model state used for these features. Geometry must be measured
        # against checkpoint anchors, not silently reconstructed defaults.
        **anchor_metadata,
        "records": records,
    }
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    temporary_out = f"{args.out}.tmp"
    torch.save(out, temporary_out)
    os.replace(temporary_out, args.out)
    print(
        f"wrote {len(records)} image records / {retained_proposals} proposals "
        f"to {args.out}"
    )


if __name__ == "__main__":
    main()
