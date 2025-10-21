import blenderproc as bproc

import argparse
import cv2
import numpy as np
import os
import trimesh

from glob import glob


def get_norm_info(mesh_path):
    mesh = trimesh.load(mesh_path, force="mesh")

    model_points = trimesh.sample.sample_surface(mesh, 1024)[0]
    model_points = model_points.astype(np.float32)

    min_value = np.min(model_points, axis=0)
    max_value = np.max(model_points, axis=0)

    radius = max(np.linalg.norm(max_value), np.linalg.norm(min_value))

    return 1 / (2 * radius)


def main(root_dir): 
    cad_path = glob(os.path.join(root_dir, "*.ply"))[0]
    output_dir = os.path.join(root_dir, "outputs")

    render_dir = os.path.dirname(os.path.abspath(__file__))
    cnos_cam_fpath = os.path.join(render_dir, "../Instance_Segmentation_Model/utils/poses/predefined_poses/cam_poses_level0.npy")
    cam_poses = np.load(cnos_cam_fpath)

    bproc.init()

    scale = get_norm_info(cad_path)

    for idx, cam_pose in enumerate(cam_poses):
        bproc.clean_up()

        obj = bproc.loader.load_obj(cad_path)[0]
        obj.set_scale([scale, scale, scale])
        obj.set_cp("category_id", 1)

        cam_pose[:3, 1:3] = -cam_pose[:3, 1:3]
        cam_pose[:3, -1] = cam_pose[:3, -1] * 0.001 * 2
        bproc.camera.add_camera_pose(cam_pose)
        
        light_scale = 2.5
        light_energy = 1000
        light1 = bproc.types.Light()
        light1.set_type("POINT")
        light1.set_location([light_scale*cam_pose[:3, -1][0], light_scale*cam_pose[:3, -1][1], light_scale*cam_pose[:3, -1][2]])
        light1.set_energy(light_energy)

        bproc.renderer.set_max_amount_of_samples(50)
        data = bproc.renderer.render()
        data.update(bproc.renderer.render_nocs())
        
        save_fpath = os.path.join(output_dir, "templates")
        if not os.path.exists(save_fpath):
            os.makedirs(save_fpath)

        color_bgr_0 = data["colors"][0]
        color_bgr_0[..., :3] = color_bgr_0[..., :3][..., ::-1]
        cv2.imwrite(os.path.join(save_fpath,"rgb_"+str(idx)+".png"), color_bgr_0)

        mask_0 = data["nocs"][0][..., -1]
        cv2.imwrite(os.path.join(save_fpath,"mask_"+str(idx)+".png"), mask_0*255)
        
        xyz_0 = 2*(data["nocs"][0][..., :3] - 0.5)
        np.save(os.path.join(save_fpath,"xyz_"+str(idx)+".npy"), xyz_0.astype(np.float16))


if __name__ == "__main__": 
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--root_dir", default="../Data/Example")
    root_dir = parser.parse_args().root_dir

    main(root_dir)