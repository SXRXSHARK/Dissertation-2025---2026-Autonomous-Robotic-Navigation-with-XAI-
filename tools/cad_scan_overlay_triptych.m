%% =========================================================
%  CAD / Scan / Overlay figure for aligned registration view
%  Change bag_name to whichever bag you want
%% =========================================================
clear; clc; close all;

% -----------------------------
% Choose one bag
% -----------------------------
bag_name = "wing_3d_scan_-_4th_Hole";
% bag_name = "wing_3d_scan_-_1st_Hole";
% bag_name = "wing_3d_scan_-_2nd_Hole";
% bag_name = "wing_3d_scan_-_3rd_Hole";

scan_path   = fullfile("/home/saras/slam_ws/logs/eval_aligned", bag_name, ...
    "aligned_merged_scan_table3_final.pcd");
cad_path    = "/home/saras/slam_ws/tools/a380_wing_gazebo_world_ref.pcd";
regions_path = "/home/saras/slam_ws/tools/Wing_380_Final2_gazebo_world_v1.json";

out_path = fullfile("/home/saras/slam_ws/logs/eval_aligned", bag_name, ...
    "cad_scan_overlay_triptych.png");

% -----------------------------
% Read point clouds
% -----------------------------
scan_pc = pcread(scan_path);
cad_pc  = pcread(cad_path);

% Optional downsampling to speed up plotting
gridStep = 0.03;
scan_pc = pcdownsample(scan_pc, "gridAverage", gridStep);
cad_pc  = pcdownsample(cad_pc,  "gridAverage", gridStep);

scan_xyz = scan_pc.Location;
cad_xyz  = cad_pc.Location;

% -----------------------------
% Load regions JSON
% -----------------------------
txt = fileread(regions_path);
data = jsondecode(txt);

if isstruct(data) && isfield(data, "regions")
    regions = data.regions;
else
    regions = data;
end

% -----------------------------
% Common axis limits
% -----------------------------
all_xyz = [scan_xyz; cad_xyz];
xmin = min(all_xyz(:,1)); xmax = max(all_xyz(:,1));
ymin = min(all_xyz(:,2)); ymax = max(all_xyz(:,2));
zmin = min(all_xyz(:,3)); zmax = max(all_xyz(:,3));

pad = 0.05;
xr = [xmin-pad, xmax+pad];
yr = [ymin-pad, ymax+pad];
zr = [zmin-pad, zmax+pad];

% -----------------------------
% Create figure
% -----------------------------
fig = figure('Color','w', 'Position',[100 100 1800 600]);
t = tiledlayout(1,3, 'TileSpacing','compact', 'Padding','compact');

% =========================================================
% 1) Scan only
% =========================================================
ax1 = nexttile;
pcshow(scan_pc.Location, repmat([1 0.1 0.1], scan_pc.Count, 1), ...
    'MarkerSize', 25);
title('Aligned Scan Only', 'FontWeight','bold');
xlabel('X'); ylabel('Y'); zlabel('Z');
grid on; axis equal;
xlim(xr); ylim(yr); zlim(zr);
view(35,20);

% =========================================================
% 2) CAD only
% =========================================================
ax2 = nexttile;
pcshow(cad_pc.Location, repmat([0.1 0.4 1.0], cad_pc.Count, 1), ...
    'MarkerSize', 25);
title('CAD Reference Only', 'FontWeight','bold');
xlabel('X'); ylabel('Y'); zlabel('Z');
grid on; axis equal;
xlim(xr); ylim(yr); zlim(zr);
view(35,20);

% =========================================================
% 3) Overlay: CAD + Scan + Regions
% =========================================================
ax3 = nexttile;
hold on;

pcshow(cad_pc.Location, repmat([0.1 0.4 1.0], cad_pc.Count, 1), ...
    'MarkerSize', 20);
pcshow(scan_pc.Location, repmat([1.0 0.1 0.1], scan_pc.Count, 1), ...
    'MarkerSize', 25);

for i = 1:numel(regions)
    r = regions(i);

    draw_bbox( ...
        r.x_min, r.x_max, ...
        r.y_min, r.y_max, ...
        r.z_min, r.z_max, ...
        [0 0.75 0] ...
    );
end

title('CAD + Aligned Scan + Regions', 'FontWeight','bold');
xlabel('X'); ylabel('Y'); zlabel('Z');
grid on; axis equal;
xlim(xr); ylim(yr); zlim(zr);
view(35,20);
hold off;

sgtitle("Registration visualisation: " + strrep(bag_name, "_", "\_"), ...
    'FontWeight','bold', 'FontSize', 14);

exportgraphics(fig, out_path, 'Resolution', 300);
fprintf('Saved figure to:\n%s\n', out_path);

%% =========================================================
% Local function: draw 3D bbox
%% =========================================================
function draw_bbox(xmin,xmax,ymin,ymax,zmin,zmax,color_rgb)

pts = [ ...
    xmin ymin zmin;
    xmax ymin zmin;
    xmax ymax zmin;
    xmin ymax zmin;
    xmin ymin zmax;
    xmax ymin zmax;
    xmax ymax zmax;
    xmin ymax zmax];

edges = [ ...
    1 2; 2 3; 3 4; 4 1; ...
    5 6; 6 7; 7 8; 8 5; ...
    1 5; 2 6; 3 7; 4 8];

for e = 1:size(edges,1)
    p1 = pts(edges(e,1),:);
    p2 = pts(edges(e,2),:);
    plot3([p1(1) p2(1)], [p1(2) p2(2)], [p1(3) p2(3)], ...
        '-', 'Color', color_rgb, 'LineWidth', 1.2);
end
end
