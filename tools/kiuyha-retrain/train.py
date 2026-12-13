"""Kiuyha retrain entry point with an explicit IoU-loss knob.

Stock Ultralytics 8.4.164 has NO train arg to choose the IoU loss:
BboxLoss.forward hardcodes bbox_iou(..., CIoU=True), and YOLO26
(reg_max=1) replaces DFL with a normalized L1 under the `dfl` gain.
Loss gains are the only knobs (box=7.5, cls=0.5, dfl=1.5 defaults).

--iou-loss ciou  stock behaviour, no patch (identical to `yolo detect train`).
--iou-loss siou  SIoU (Gevorgyan 2022): L = 1-IoU + (Delta+Omega)/2,
                 angle-modulated distance + shape cost (theta=4).
--iou-loss eiou  EIoU: L = 1-IoU + center-dist + per-dim w/h penalties.
                 Penalizes uniform box inflation far harder than SIoU
                 (SIoU shape term at 1.5x inflation is only ~0.013).

The patch replaces ONLY the IoU term inside BboxLoss.forward; the
DFL/L1 branch, classification loss, gains and the TaskAlignedAssigner
(still CIoU-based assignment) are untouched. Before patching it asserts
the stock source still contains 'CIoU=True' so an upstream change fails
loud instead of silently training with the wrong loss.

--smoke  compute the chosen IoU loss on dummy boxes and assert known
         values (identical boxes -> 0; inflated/shifted -> > 0, finite).
         The workflow runs this before training when iou_loss != ciou.
"""
import argparse
import inspect
import sys


def siou_loss(pred, target, eps=1e-7):
    """pred/target: (N,4) xyxy tensors. Returns (N,) SIoU loss."""
    import torch

    px1, py1, px2, py2 = pred.unbind(-1)
    tx1, ty1, tx2, ty2 = target.unbind(-1)
    pw, ph = (px2 - px1).clamp(min=eps), (py2 - py1).clamp(min=eps)
    tw, th = (tx2 - tx1).clamp(min=eps), (ty2 - ty1).clamp(min=eps)
    inter = (torch.min(px2, tx2) - torch.max(px1, tx1)).clamp(min=0) * (
        torch.min(py2, ty2) - torch.max(py1, ty1)
    ).clamp(min=0)
    union = pw * ph + tw * th - inter + eps
    iou = inter / union
    pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
    tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
    dx, dy = pcx - tcx, pcy - tcy
    sigma = torch.sqrt(dx * dx + dy * dy + eps)
    sin_alpha = (dy.abs() / sigma).clamp(max=1.0)
    angle_cost = torch.cos(2 * torch.arcsin(sin_alpha) - torch.pi / 2)  # Lambda
    gamma = 2 - angle_cost
    cw = (torch.max(px2, tx2) - torch.min(px1, tx1)).clamp(min=eps)
    ch = (torch.max(py2, ty2) - torch.min(py1, ty1)).clamp(min=eps)
    rho_x = (dx / cw) ** 2
    rho_y = (dy / ch) ** 2
    distance_cost = (1 - torch.exp(-gamma * rho_x)) + (1 - torch.exp(-gamma * rho_y))  # Delta
    omega_w = (pw - tw).abs() / torch.max(pw, tw)
    omega_h = (ph - th).abs() / torch.max(ph, th)
    shape_cost = (1 - torch.exp(-omega_w)) ** 4 + (1 - torch.exp(-omega_h)) ** 4  # Omega, theta=4
    return 1 - iou + (distance_cost + shape_cost) / 2


def eiou_loss(pred, target, eps=1e-7):
    """pred/target: (N,4) xyxy tensors. Returns (N,) EIoU loss."""
    import torch

    px1, py1, px2, py2 = pred.unbind(-1)
    tx1, ty1, tx2, ty2 = target.unbind(-1)
    pw, ph = (px2 - px1).clamp(min=eps), (py2 - py1).clamp(min=eps)
    tw, th = (tx2 - tx1).clamp(min=eps), (ty2 - ty1).clamp(min=eps)
    inter = (torch.min(px2, tx2) - torch.max(px1, tx1)).clamp(min=0) * (
        torch.min(py2, ty2) - torch.max(py1, ty1)
    ).clamp(min=0)
    union = pw * ph + tw * th - inter + eps
    iou = inter / union
    pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
    tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
    cw = (torch.max(px2, tx2) - torch.min(px1, tx1)).clamp(min=eps)
    ch = (torch.max(py2, ty2) - torch.min(py1, ty1)).clamp(min=eps)
    center = ((pcx - tcx) ** 2 + (pcy - tcy) ** 2) / (cw ** 2 + ch ** 2 + eps)
    shape = (pw - tw) ** 2 / (cw ** 2 + eps) + (ph - th) ** 2 / (ch ** 2 + eps)
    return 1 - iou + center + shape


def patch_bbox_loss(kind):
    """Replace the IoU term of ultralytics BboxLoss.forward with `kind`."""
    import torch.nn.functional as F
    from ultralytics.utils import loss as loss_mod
    from ultralytics.utils.tal import bbox2dist

    src = inspect.getsource(loss_mod.BboxLoss.forward)
    assert "CIoU=True" in src, "stock BboxLoss.forward changed upstream; refusing to patch blind"
    fn = {"siou": siou_loss, "eiou": eiou_loss}[kind]

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, imgsz, stride):
        fg_idx = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg_idx].sum(-1, keepdim=True)
        loss_iou = (fn(pred_bboxes[fg_idx], target_bboxes[fg_idx]).unsqueeze(-1) * weight).sum() / target_scores_sum
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_idx].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_idx]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pd = pred_dist * stride
            pd[..., 0::2] /= imgsz[1]
            pd[..., 1::2] /= imgsz[0]
            loss_dfl = (F.l1_loss(pd[fg_idx], target_ltrb[fg_idx], reduction="none").mean(-1, keepdim=True) * weight)
            loss_dfl = loss_dfl.sum() / target_scores_sum
        return loss_iou, loss_dfl

    loss_mod.BboxLoss.forward = forward
    print(f"BboxLoss patched: IoU term = {kind} (assigner + DFL/L1 + gains unchanged)", flush=True)


def smoke(kind):
    import torch

    gt = torch.tensor([[100.0, 100.0, 300.0, 160.0]])          # wide-short shout-like box
    same = gt.clone()
    inflated = torch.tensor([[75.0, 70.0, 325.0, 190.0]])       # 1.25x w, 2x h about center
    shifted = torch.tensor([[140.0, 110.0, 340.0, 170.0]])
    fn = {"siou": siou_loss, "eiou": eiou_loss}[kind]
    for name, pred in (("identical", same), ("inflated", inflated), ("shifted", shifted)):
        v = float(fn(pred, gt)[0])
        print(f"smoke {kind} {name}: {v:.4f}")
        assert v == v and abs(v) != float("inf"), "non-finite loss"
        if name == "identical":
            assert abs(v) < 1e-5, f"identical boxes must give ~0, got {v}"
        else:
            assert v > 0.05, f"{name} boxes must give >0.05, got {v}"
    # gradient flows
    p = inflated.clone().requires_grad_(True)
    fn(p, gt).sum().backward()
    assert p.grad is not None and bool((p.grad != 0).any()), "no gradient"
    print(f"smoke {kind}: PASS (grad ok)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iou-loss", choices=["ciou", "siou", "eiou"], default="ciou")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model", default="start.pt")
    ap.add_argument("--data", default="darkmix3-data/data.yaml")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", default="wudang-s0")
    ap.add_argument("--project", default="runs")
    args = ap.parse_args()

    if args.smoke:
        if args.iou_loss == "ciou":
            print("smoke ciou: stock path, nothing to patch")
            return
        smoke(args.iou_loss)
        patch_bbox_loss(args.iou_loss)  # also proves the patch installs on this ultralytics
        return

    if args.iou_loss != "ciou":
        smoke(args.iou_loss)
        patch_bbox_loss(args.iou_loss)
    else:
        print("IoU loss: stock CIoU (+ normalized L1 for YOLO26 reg_max=1), gains box=7.5 cls=0.5 dfl=1.5")

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data, imgsz=1024, batch=8, workers=3, device="cpu",
        epochs=args.epochs, patience=100, freeze=9, optimizer="AdamW",
        lr0=0.0005, cos_lr=True, degrees=5, fliplr=0.0, plots=False,
        save_period=2, seed=args.seed, project=args.project, name=args.arm,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
