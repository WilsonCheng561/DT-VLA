import open3d as o3d

pcd = o3d.io.read_point_cloud(
    "/home/wcheng31/lerobot/cwz/render_all_40/libero_10/task_00_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket/render_info/scene_cloud.ply"
)

print(pcd)
print("points:", len(pcd.points))

o3d.visualization.draw_geometries([pcd])


# python /home/wcheng31/lerobot/cwz/check_open3d.py