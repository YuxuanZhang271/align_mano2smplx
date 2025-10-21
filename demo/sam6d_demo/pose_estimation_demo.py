import argparse
import cv2
import gorilla
import importlib
import json
import numpy as np
import os
import random
import sys
import torch
import trimesh

from glob import glob
from os import path as osp
from PIL import Image
from pycocotools import mask as cocomask
from torchvision import transforms

from utils.data_utils import load_im, get_bbox, get_point_cloud_from_depth, get_resize_rgb_choose
from utils.draw_utils import draw_detections

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..", "Pose_Estimation_Model")
sys.path.append(os.path.join(ROOT_DIR, "provider"))
sys.path.append(os.path.join(ROOT_DIR, "utils"))
sys.path.append(os.path.join(ROOT_DIR, "model"))
sys.path.append(os.path.join(BASE_DIR, "model", "pointnet2"))

rgb_transform = transforms.Compose([transforms.ToTensor(), 
                                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                         std=[0.229, 0.224, 0.225])])


def visualize(rgb, pred_rot, pred_trans, model_points, K, save_path):
    img = draw_detections(rgb, pred_rot, pred_trans, model_points, K, color=(255, 0, 0))
    img = Image.fromarray(np.uint8(img))
    img.save(save_path)
    prediction = Image.open(save_path)
    
    rgb = Image.fromarray(np.uint8(rgb))
    img = np.array(img)
    concat = Image.new("RGB", (img.shape[1] + prediction.size[0], img.shape[0]))
    concat.paste(rgb, (0, 0))
    concat.paste(prediction, (img.shape[1], 0))
    return concat


def _get_template(path, cfg, tem_index=1):
    rgb_path = os.path.join(path, "rgb_"+str(tem_index)+".png")
    mask_path = os.path.join(path, "mask_"+str(tem_index)+".png")
    xyz_path = os.path.join(path, "xyz_"+str(tem_index)+".npy")

    rgb = load_im(rgb_path).astype(np.uint8)
    xyz = np.load(xyz_path).astype(np.float32) / 1000.0  
    mask = load_im(mask_path).astype(np.uint8) == 255

    bbox = get_bbox(mask)
    y1, y2, x1, x2 = bbox
    mask = mask[y1:y2, x1:x2]

    rgb = rgb[:,:,::-1][y1:y2, x1:x2, :]
    if cfg.rgb_mask_flag:
        rgb = rgb * (mask[:,:,None]>0).astype(np.uint8)

    rgb = cv2.resize(rgb, (cfg.img_size, cfg.img_size), interpolation=cv2.INTER_LINEAR)
    rgb = rgb_transform(np.array(rgb))

    choose = (mask>0).astype(np.float32).flatten().nonzero()[0]
    if len(choose) <= cfg.n_sample_template_point:
        choose_idx = np.random.choice(np.arange(len(choose)), cfg.n_sample_template_point)
    else:
        choose_idx = np.random.choice(np.arange(len(choose)), cfg.n_sample_template_point, replace=False)
    choose = choose[choose_idx]
    xyz = xyz[y1:y2, x1:x2, :].reshape((-1, 3))[choose, :]

    rgb_choose = get_resize_rgb_choose(choose, [y1, y2, x1, x2], cfg.img_size)
    return rgb, rgb_choose, xyz


def get_templates(path, cfg):
    n_template_view = cfg.n_template_view
    all_tem = []
    all_tem_choose = []
    all_tem_pts = []

    total_nView = 42
    for v in range(n_template_view):
        i = int(total_nView / n_template_view * v)
        tem, tem_choose, tem_pts = _get_template(path, cfg, i)
        all_tem.append(torch.FloatTensor(tem).unsqueeze(0).cuda())
        all_tem_choose.append(torch.IntTensor(tem_choose).long().unsqueeze(0).cuda())
        all_tem_pts.append(torch.FloatTensor(tem_pts).unsqueeze(0).cuda())
    return all_tem, all_tem_pts, all_tem_choose


def get_test_data(rgb_path, depth_path, cam_path, cad_path, seg_path, det_score_thresh, cfg):
    # ---- load detections above threshold
    with open(seg_path) as f:
        raw_dets = json.load(f)
    dets = [d for d in raw_dets if d.get('score', 0.0) >= det_score_thresh]

    # ---- load camera / images / depth / point cloud
    cam_info = json.load(open(cam_path))
    K = np.array(cam_info['cam_K']).reshape(3, 3)
    whole_image = load_im(rgb_path).astype(np.uint8)
    if whole_image.ndim == 2:
        whole_image = np.repeat(whole_image[:, :, None], 3, axis=2)
    whole_image = whole_image[:, :, :3]

    # depth to meters: (raw_depth * scale) / 1000 if raw is in mm; many JSONs store scale already in meters.
    depth_scale = cam_info.get('depth_scale', 1.0)
    whole_depth = load_im(depth_path).astype(np.float32) * float(depth_scale)
    # If your raw depth is in millimeters and depth_scale==1, uncomment next line:
    # whole_depth = whole_depth / 1000.0

    H, W = whole_depth.shape[:2]
    whole_pts = get_point_cloud_from_depth(whole_depth, K)

    # ---- model sampling (meters)
    mesh = trimesh.load_mesh(cad_path)
    model_points = mesh.sample(cfg.n_sample_model_point).astype(np.float32) / 1000.0
    radius = np.max(np.linalg.norm(model_points, axis=1))  # meters

    # ---- accumulators
    all_rgb, all_cloud, all_rgb_choose, all_score, all_dets = [], [], [], [], []

    # ---- instrumentation counters
    c_total = len(dets)
    c_lowmask = c_empty = c_too_few_after_radius = c_no_choose = c_bbox_clip = 0

    for inst in dets:
        seg = inst['segmentation']
        score = float(inst.get('score', 0.0))

        # decode to 2-D mask robustly (handles dict/list RLE or polygon)
        h, w = (seg['size'] if isinstance(seg, dict) and 'size' in seg else (H, W))
        try:
            rle = cocomask.frPyObjects(seg, h, w)
        except Exception:
            rle = seg
        mask = cocomask.decode(rle)
        if mask.ndim == 3:                      # H×W×N (multi-component)
            mask = np.any(mask, axis=2)
        mask = (mask > 0)

        # intersect with valid depth
        mask = np.logical_and(mask, whole_depth > 0)

        # reject tiny masks (pre-bbox)
        if np.count_nonzero(mask) <= 32:
            c_lowmask += 1
            continue

        # bbox with clipping to image bounds
        y1, y2, x1, x2 = get_bbox(mask)
        y1 = max(0, min(H - 1, y1)); y2 = max(0, min(H, y2))
        x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W, x2))
        if (y2 - y1) < 2 or (x2 - x1) < 2:
            c_bbox_clip += 1
            continue

        # crop mask & choose pixels
        mask_c = mask[y1:y2, x1:x2]
        choose = mask_c.astype(np.float32).ravel().nonzero()[0]
        if choose.size == 0:
            c_no_choose += 1
            continue

        # gather 3D points (meters)
        cloud = whole_pts[y1:y2, x1:x2, :].reshape(-1, 3)[choose, :]
        if cloud.shape[0] == 0:
            c_empty += 1
            continue

        # robust center & radius gating (slightly looser than 1.2 to survive sparse masks)
        center = np.median(cloud, axis=0)   # median is robust to outliers
        flag = np.linalg.norm(cloud - center[None, :], axis=1) < radius * 1.8
        if np.count_nonzero(flag) < 4:
            # fallback: keep top-N closest to center instead of dropping the instance
            if cloud.shape[0] >= 4:
                d = np.linalg.norm(cloud - center[None, :], axis=1)
                keep = np.argsort(d)[:max(4, min(32, cloud.shape[0]))]
                flag = np.zeros_like(d, dtype=bool)
                flag[keep] = True
            else:
                c_too_few_after_radius += 1
                continue

        # apply flag
        choose = choose[flag]
        cloud = cloud[flag]

        # sample to target count
        n_obs = cfg.n_sample_observed_point
        if choose.size < n_obs:
            idx = np.random.choice(np.arange(choose.size), n_obs)
        else:
            idx = np.random.choice(np.arange(choose.size), n_obs, replace=False)
        choose = choose[idx]
        cloud = cloud[idx]

        # RGB crop
        rgb = whole_image[y1:y2, x1:x2, ::-1]  # BGR->RGB
        if cfg.rgb_mask_flag:
            rgb = rgb * (mask_c[:, :, None].astype(np.uint8))
        rgb = cv2.resize(rgb, (cfg.img_size, cfg.img_size), interpolation=cv2.INTER_LINEAR)
        rgb = rgb_transform(np.array(rgb))
        rgb_choose = get_resize_rgb_choose(choose, [y1, y2, x1, x2], cfg.img_size)

        # push
        all_rgb.append(torch.FloatTensor(rgb))
        all_cloud.append(torch.FloatTensor(cloud))
        all_rgb_choose.append(torch.IntTensor(rgb_choose).long())
        all_score.append(score)
        all_dets.append(inst)

    # early exit if nothing survived (prevents torch.stack crash)
    if len(all_cloud) == 0:
        # helpful one-line debug summary
        print(
            f"[DBG] No valid instances. total={c_total}  "
            f"tiny_mask={c_lowmask} empty3d={c_empty} no_choose={c_no_choose} "
            f"bbox_clip={c_bbox_clip} few_after_radius={c_too_few_after_radius}"
        )
        return None, whole_image, whole_pts.reshape(-1, 3), model_points, []

    # pack tensors
    ret = {
        'pts'        : torch.stack(all_cloud).cuda(),
        'rgb'        : torch.stack(all_rgb).cuda(),
        'rgb_choose' : torch.stack(all_rgb_choose).cuda(),
        'score'      : torch.FloatTensor(all_score).cuda(),
    }
    ninst = ret['pts'].size(0)
    ret['model'] = torch.FloatTensor(model_points).unsqueeze(0).repeat(ninst, 1, 1).cuda()
    ret['K']     = torch.FloatTensor(K).unsqueeze(0).repeat(ninst, 1, 1).cuda()
    return ret, whole_image, whole_pts.reshape(-1, 3), model_points, all_dets


def main(root_dir, cfg): 
    random.seed(cfg.rd_seed)
    torch.manual_seed(cfg.rd_seed)

    print("=> creating model ...")
    MODEL = importlib.import_module(cfg.model_name)
    model = MODEL.Net(cfg.model)
    model = model.cuda()
    model.eval()
    checkpoint = os.path.join(os.path.dirname((os.path.abspath(__file__))), "checkpoints", "sam-6d-pem-base.pth")
    gorilla.solver.load_checkpoint(model=model, filename=checkpoint)

    print("=> extracting templates ...")
    tem_path = os.path.join(cfg.output_dir, "templates")
    all_tem, all_tem_pts, all_tem_choose = get_templates(tem_path, cfg.test_dataset)
    with torch.no_grad():
        all_tem_pts, all_tem_feat = model.feature_extraction.get_obj_feats(all_tem, all_tem_pts, all_tem_choose)

    img_num = len(rgb_paths)
    i = 0
    for rgb_path in rgb_paths: 
        basename = os.path.basename(rgb_path)
        depth_path = os.path.join(root_dir, "depth", basename)
        index, _ = os.path.splitext(basename)
        seg_path = os.path.join(root_dir, f"outputs/sam6d_results/{index}_detection_ism.json")

        print("=> loading input data ...")
        input_data, img, whole_pts, model_points, detections = get_test_data(
            rgb_path, depth_path, cfg.cam_path, cfg.cad_path, seg_path, 
            cfg.det_score_thresh, cfg.test_dataset
        )
        if input_data is None:
            print(f"[INFO] no valid instances for {index}; skipping.")
            continue
        ninstance = input_data["pts"].size(0)
        
        print("=> running model ...")
        with torch.no_grad():
            input_data["dense_po"] = all_tem_pts.repeat(ninstance,1,1)
            input_data["dense_fo"] = all_tem_feat.repeat(ninstance,1,1)
            out = model(input_data)

        if "pred_pose_score" in out.keys():
            pose_scores = out["pred_pose_score"] * out["score"]
        else:
            pose_scores = out["score"]
        pose_scores = pose_scores.detach().cpu().numpy()
        pred_rot = out["pred_R"].detach().cpu().numpy()
        pred_trans = out["pred_t"].detach().cpu().numpy() * 1000

        print("=> saving results ...")
        os.makedirs(f"{cfg.output_dir}/sam6d_results", exist_ok=True)
        for idx, det in enumerate(detections):
            detections[idx]["score"] = float(pose_scores[idx])
            detections[idx]["R"] = list(pred_rot[idx].tolist())
            detections[idx]["t"] = list(pred_trans[idx].tolist())

        with open(os.path.join(f"{cfg.output_dir}/sam6d_results", f"{index}_detection_pem.json"), "w") as f:
            json.dump(detections, f)

        print("=> visualizating ...")
        save_path = os.path.join(f"{cfg.output_dir}/sam6d_results", f"{index}_vis_pem.png")
        valid_masks = pose_scores == pose_scores.max()
        K = input_data["K"].detach().cpu().numpy()[valid_masks]
        vis_img = visualize(img, pred_rot[valid_masks], pred_trans[valid_masks], model_points*1000, K, save_path)
        vis_img.save(save_path)

        i += 1
        if i % 100 == 0: 
            print(f"{i}/{img_num} completed. ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--root_dir", default="../Data/Example")
    root_dir = parser.parse_args().root_dir
    
    output_dir = os.path.join(root_dir, "outputs")
    cad_path = glob(os.path.join(root_dir, "*.ply"))[0]
    cam_path = glob(os.path.join(root_dir, "*.json"))[0]
    rgb_paths = sorted(glob(os.path.join(root_dir, "rgb", "*.png")))

    cfg            = gorilla.Config.fromfile("config/base.yaml")
    cfg.exp_name   = "pose_estimation_model_base_id0"
    cfg.gpus       = "0"
    cfg.model_name = "pose_estimation_model"
    cfg.log_dir    = "log/pose_estimation_model_base_id0"
    cfg.test_iter  = 600000

    cfg.output_dir = output_dir
    cfg.cad_path   = cad_path
    cfg.cam_path   = cam_path

    cfg.det_score_thresh = 0.2
    gorilla.utils.set_cuda_visible_devices(gpu_ids=cfg.gpus)

    main(root_dir, cfg)