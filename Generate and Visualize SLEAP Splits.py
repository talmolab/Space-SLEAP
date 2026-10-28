!pip install sleap-io[all] #if needed

from pathlib import Path
import sleap_io as sio
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import IPython.display as display
import re
from datetime import datetime
import imageio
import cv2
import seaborn as sns


#======Generate Splits======

clean_labels_folder = Path("/path/to/folder/with/clean/slp label files/")

sources = [
    {
        "source_name": "raw",
        "filename": clean_labels_folder / "raw.v002.slp",
    },
    {
        "source_name": "rescaled",
        "filename": clean_labels_folder / "rescaled.v002.slp",
    },
    {
        "source_name": "undistorted",
        "filename": clean_labels_folder / "undistorted.v002.slp",
    },
]

#Here we generate 3 seeds for redundancy, only one is needed
split_seeds = [0, 42, 1024]

#80:10:10 splits
split_train_frac = 0.8
split_val_frac = 0.1
split_test_frac = 0.1

# Calculate split frame counts.
labels = sio.load_slp(sources[0]["filename"])
labels.remove_predictions(clean=True)
n_frames = len(labels)
n_train = int(split_train_frac * n_frames)
n_val = int(split_val_frac * n_frames)
n_test = n_frames - n_train - n_val


# Generate splits.
splits_metadata = []
for seed in split_seeds:
    # Sample split frames for the current seed.
    frame_inds = np.arange(n_frames)
    rng = np.random.default_rng(seed)
    rng.shuffle(frame_inds)
    frame_inds_train = frame_inds[:n_train]
    frame_inds_val = frame_inds[n_train:n_train+n_val]
    frame_inds_test = frame_inds[-n_test:]

    for source in sources:
        t0 = time.time()
        source_name = source["source_name"]
        source_file = source["filename"]

        # Load source labels
        labels = sio.load_file(source_file)
        labels.remove_predictions(clean=True)
        print(f"Loaded source labels: {source_file}")
        print(labels)

        # Extract frames for each split.
        labels_train = labels.extract(frame_inds_train)
        labels_val = labels.extract(frame_inds_val)
        labels_test = labels.extract(frame_inds_test)
        labels_set = sio.LabelsSet({"train": labels_train, "val": labels_val, "test": labels_test})
        print(f"Created splits: {labels_set}")

        # Export and save.
        splits_save_folder = clean_labels_folder / f"splits.{source_name}.seed={seed}"
        labels_set.save(splits_save_folder, embed=False, format="slp")

        dt = time.time() - t0
        print(f"Saved splits: {splits_save_folder} [{(dt / 60):.1f} mins]")

        # Save metadata
        splits_metadata.append({
            "source": source_name,
            "source_file": source_file.as_posix(),
            "seed": seed,
            "splits_folder": splits_save_folder.as_posix(),
            "train_path": (splits_save_folder / "train.slp").as_posix(),
            "val_path": (splits_save_folder / "val.slp").as_posix(),
            "test_path": (splits_save_folder / "test.slp").as_posix(),
        })
        print()

# Save metadata
pd.DataFrame(splits_metadata).to_csv(clean_labels_folder / "splits_metadata.csv")
print("Saved splits metadata:", clean_labels_folder / "splits_metadata.csv")


# Verify that video files copied without issue
print("\nVerifying updated SLP files...")

# Select a sample split (e.g., the first one in splits_metadata)
sample_split = splits_metadata[0]
sample_slp_paths = [
    sample_split["train_path"],
    sample_split["val_path"],
    sample_split["test_path"],
]

for slp_path_str in sample_slp_paths:
    slp_path = Path(slp_path_str)
    print(f"\nLoading and verifying: {slp_path}")

    try:
        # Load the SLP file
        labels = sio.load_slp(slp_path)

        # Iterate through labels.videos and print filenames
        if labels.videos:
            for i, video in enumerate(labels.videos):
                print(f"  Video {i+1} path: {video.filename}")
        else:
            print("  No videos found in this SLP file.")
    except Exception as e:
        print(f"  Error loading or processing {slp_path}: {e}")

print("\nVerification complete.")


# Spot check to make sure frames are aligned
for split in splits_metadata:
    labels_train = sio.load_slp(split["train_path"])
    labels_val = sio.load_slp(split["val_path"])
    labels_test = sio.load_slp(split["test_path"])

    first_lfs = [labels[0] for labels in [labels_train, labels_val, labels_test]]
    last_lfs = [labels[-1] for labels in [labels_train, labels_val, labels_test]]

    plt.figure(figsize=(12, 6), dpi=120)

    source_name = split["source"]
    seed = split["seed"]
    plt.suptitle(f"{source_name} / seed = {seed}")

    plt.subplot(2, 3, 1)
    lf = first_lfs[0]
    plt.imshow(lf.image)
    pts = np.concatenate([inst.numpy() for inst in lf], axis=0)
    plt.plot(pts[:, 0], pts[:, 1], ".")
    plt.title("Train / first frame")

    plt.subplot(2, 3, 2)
    lf = first_lfs[1]
    plt.imshow(lf.image)
    pts = np.concatenate([inst.numpy() for inst in lf], axis=0)
    plt.plot(pts[:, 0], pts[:, 1], ".")
    plt.title("Val / first frame")

    plt.subplot(2, 3, 3)
    lf = first_lfs[2]
    plt.imshow(lf.image)
    pts = np.concatenate([inst.numpy() for inst in lf], axis=0)
    plt.plot(pts[:, 0], pts[:, 1], ".")
    plt.title("Test / first frame")


    plt.subplot(2, 3, 4)
    lf = last_lfs[0]
    plt.imshow(lf.image)
    pts = np.concatenate([inst.numpy() for inst in lf], axis=0)
    plt.plot(pts[:, 0], pts[:, 1], ".")
    plt.title("Train / last frame")

    plt.subplot(2, 3, 5)
    lf = last_lfs[1]
    plt.imshow(lf.image)
    pts = np.concatenate([inst.numpy() for inst in lf], axis=0)
    plt.plot(pts[:, 0], pts[:, 1], ".")
    plt.title("Val / last frame")

    plt.subplot(2, 3, 6)
    lf = last_lfs[2]

    plt.imshow(lf.image)
    pts = np.concatenate([inst.numpy() for inst in lf], axis=0)
    plt.plot(pts[:, 0], pts[:, 1], ".")
    plt.title("Test / last frame")


#======Visualize Splits Distributions======

#Paths to splits (here we just focus on split 0 )
test_splt = '/Path/to/splits.undistorted.seed=0/test.slp'
train_splt = '/Path/to/splits.undistorted.seed=0/train.slp'
val_splt = '/Path/to/splits.undistorted.seed=0/val.slp'

#Path to full video dataset
video_inventory = '/Path/to/video/dataset'


# Crawl through splits files and tabulate videos and frames
def extract_labeled_frames(slp_path, split_name):
    """Loads a SLEAP dataset and extracts information about labeled frames."""
    print(f"Loading {split_name} split...")
    labels = sio.load_slp(slp_path)
    
    records = []
    for lf in labels.labeled_frames:
        video_path = Path(lf.video.filename)
        records.append({
            "split": split_name,
            "video_filename": video_path.name,
            "video_path": lf.video.filename,
            "frame_idx": lf.frame_idx
        })
    
    return pd.DataFrame(records)

# Extract labeled frames from all splits
df_test = extract_labeled_frames(test_splt, "test")
df_train = extract_labeled_frames(train_splt, "train")
df_val = extract_labeled_frames(val_splt, "val")

# Combine into a single table
df_labeled = pd.concat([df_train, df_val, df_test], ignore_index=True)

# Display the top records and a summary table grouping by split and video
print(f"\nTotal labeled frames found: {len(df_labeled)}")
summary_df = df_labeled.groupby(["split", "video_filename"]).agg(
    labeled_frames_count=("frame_idx", "count"),
    frames_list=("frame_idx", lambda x: sorted(list(x)))
).reset_index()

display.display(summary_df.head(20))


#Crawl through and align full video dataset
def parse_video_metadata(filepath):
    """
    Parses video filepath to extract date, time, and cycle.
    """
    name = filepath.name
    path_str = str(filepath).lower()
    
    # Explicit check for cycle folder
    if "dark cycle" in path_str:
        cycle = "dark"
    elif "light cycle" in path_str:
        cycle = "light"
    else:
        cycle = "light"
        
    # Extract time/date triplet
    match = re.search(r'_(\d{2}-\d{2}-\d{2})_', name)
    dt_time = None
    
    if match:
        time_or_date_str = match.group(1)
        try:
            dt_time = datetime.strptime(time_or_date_str.replace('-', ':'), "%H:%M:%S").time()
        except ValueError:
            pass
            
    # Retrieve Day sequence
    day_match = re.search(r'day\s*(\d+)', path_str)
    if day_match:
        day_num = int(day_match.group(1))
        dt_date = f"Day {day_num:02d}"
    else:
        dt_date = "Day Unknown"
        
    return dt_date, dt_time, cycle

# Crawl inventory
video_inventory_path = Path(video_inventory)
video_files = list(video_inventory_path.glob("**/*.mp4"))

all_videos = []
for vf in video_files:
    dt_date, dt_time, cycle = parse_video_metadata(vf)
    all_videos.append({
        "video_filename": vf.name,
        "video_path": str(vf),
        "date": dt_date,
        "time": dt_time,
        "cycle": cycle
    })

df_inventory = pd.DataFrame(all_videos)
df_inventory["cycle_order"] = df_inventory["cycle"].map({"light": 0, "dark": 1})
df_inventory["time_str"] = df_inventory["time"].apply(lambda t: t.strftime("%H:%M:%S") if t else "00:00:00")

# Sort chronologically by Day, then light cycle first, dark cycle second
df_inventory = df_inventory.sort_values(by=["date", "cycle_order", "time_str"]).reset_index(drop=True)

print(f"Correctly structured {len(df_inventory)} videos:")
display.display(df_inventory[["date", "cycle", "time_str", "video_filename"]].head(40))


#Gets frame count for each inventoried video, generates global frame index, maps splits frames to it
#Get actual frame count for each video in our sorted inventory
# Reads the video metadata to get the exact frame count, or falls back to the maximum labeled frame index for that video
video_lengths = {}
for idx, row in df_inventory.iterrows():
    v_name = row["video_filename"]
    v_path = row["video_path"]

    # Default fallback: find the max labeled frame index for this video
    labeled_subset = df_labeled[df_labeled["video_filename"] == v_name]
    max_labeled_idx = int(labeled_subset["frame_idx"].max()) if not labeled_subset.empty else 0
    fallback_len = max(max_labeled_idx + 1, 1000)  # assume at least 1000 frames

    length = None

    # Try getting the exact length using OpenCV (cv2)
    try:
        cap = cv2.VideoCapture(v_path)
        if cap.isOpened():
            length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
    except Exception:
        pass

    # If OpenCV failed or returned <= 0, try imageio
    if length is None or length <= 0:
        try:
            reader = imageio.get_reader(v_path)
            length = reader.get_length()
            reader.close()
        except Exception:
            pass

    # If both readers fail, use the fallback length
    if length is None or length == float('inf') or length <= 0:
        length = fallback_len

    video_lengths[v_name] = length

# Compute global cumulative offset for each video
cumulative_offset = 0
video_offsets = {}
cycle_intervals = [] # List of tuples: (start_global_idx, end_global_idx, cycle_type, day_label)

for idx, row in df_inventory.iterrows():
    v_name = row["video_filename"]
    v_len = video_lengths[v_name]
    video_offsets[v_name] = cumulative_offset

    cycle_intervals.append({
        "start": cumulative_offset,
        "end": cumulative_offset + v_len,
        "cycle": row["cycle"],
        "date": row["date"]
    })

    cumulative_offset += v_len

# Save the total global length of the entire video inventory
total_global_frames = cumulative_offset

# Map labeled frames to the global timeline
df_labeled["global_frame_idx"] = df_labeled.apply(
    lambda r: video_offsets.get(r["video_filename"], None) + r["frame_idx"]
    if r["video_filename"] in video_offsets else None,
    axis=1
)


# Plot just the splits aligned to light cycle for labelled videos
# ax1: Vertical lines showing individual frames
# ax2: Light/Dark Cycle background ribbon
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(25, 4), sharex=True, gridspec_kw={'height_ratios': [15, 0.8]})

# Subplot 1: Splits on the y-axis
split_y_map = {"train": 2, "val": 1, "test": 0}
split_colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}

# Draw vertical bars (lines) for each labeled frame
for split, y_val in split_y_map.items():
    split_frames = df_plot[df_plot["split"] == split]["global_frame_idx"]
    ax1.vlines(split_frames, y_val - 0.45, y_val + 0.45, colors=split_colors[split], alpha=0.5, linewidth=1)

ax1.set_yticks(list(split_y_map.values()))
ax1.set_yticklabels(list(split_y_map.keys()))
ax1.set_title("Distribution of Labeled Frames Across Dataset Splits")
ax1.set_ylabel("Splits")
ax1.grid(True, axis='x', linestyle='--', alpha=0.5)

# Subplot 2: Light/Dark Cycle background
light_cycle_colors = {'light': 'yellow', 'dark': 'darkblue'}

for interval in cycle_intervals:
    color = light_cycle_colors.get(interval["cycle"])
    # Use Rectangle patches to create a clean, continuous light/dark cycle ribbon without triggering warnings
    rect_width = interval["end"] - interval["start"]
    rect = plt.Rectangle((interval["start"], 0), rect_width, 1, facecolor=color, alpha=0.6, edgecolor='none')
    ax2.add_patch(rect)

# Track the day midpoint positions and names for custom X-axis labels
day_ticks = []
day_labels = []

# Group x-axis markings by Day and draw continuous border blocks using plt.Rectangle
unique_days = df_inventory["date"].unique()
for i, day in enumerate(unique_days):
    day_intervals = [interval for interval in cycle_intervals if interval["date"] == day]
    if day_intervals:
        day_start = day_intervals[0]["start"]
        day_end = day_intervals[-1]["end"]
        day_width = day_end - day_start
        day_midpoint = (day_start + day_end) / 2

        # Add a continuous border block with no edge color
        border_rect = plt.Rectangle((day_start, 0), day_width, 1, fill=False, edgecolor='none', linewidth=0, zorder=5)
        ax2.add_patch(border_rect)

        # Save positions and names for custom ticks
        day_ticks.append(day_midpoint)
        day_labels.append(day)

ax2.set_ylim(0, 1)
ax2.set_yticks([])

# Configure X-axis to label the corresponding Day instead of the raw global frame index
ax2.set_xticks(day_ticks)
ax2.set_xticklabels(day_labels, rotation=45, ha='right')

# Set the x-axis limits to tightly fit the data for all subplots (shared x-axis)
ax1.set_xlim(df_labeled['global_frame_idx'].min(), df_labeled['global_frame_idx'].max())

# Adjust space between subplots
plt.subplots_adjust(hspace=0.01)

# Construct custom legend manually for the light cycle
from matplotlib.patches import Patch
legend_elements = [ 
    Patch(facecolor='yellow', edgecolor='none', alpha=0.6, label='Light Cycle'),
    Patch(facecolor='darkblue', edgecolor='none', alpha=0.6, label='Dark Cycle')
]
ax2.legend(handles=legend_elements, title="Light Cycle", bbox_to_anchor=(1, -6), loc='lower left', fontsize=12, title_fontsize=12)

ax1.tick_params(axis='x', labelsize=14)
ax1.tick_params(axis='y', labelsize=14)
ax2.tick_params(axis='x', labelsize=12)

plt.tight_layout()
plt.show()


# Plot split frame distributions, split frames aligned to full dataset
# ax1: KDE plot of frame densities
# ax2: Vertical lines showing individual frames
# ax3: Light/Dark Cycle background ribbon
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(25, 6), sharex=True, gridspec_kw={'height_ratios': [6, 8, 0.6]})

# Custom split mapping and colors
split_y_map = {"train": 2, "val": 1, "test": 0}
split_colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}

# Calculate day starts and transitions
day_starts_ticks = []
day_starts_labels = []
unique_days = df_inventory["date"].unique()

for day in unique_days:
    day_intervals = [interval for interval in cycle_intervals if interval["date"] == day]
    if day_intervals:
        day_start_idx = day_intervals[0]["start"]
        day_starts_ticks.append(day_start_idx)
        day_starts_labels.append(day)

# Draw thin vertical gray lines indicating the start of each day across the density and frame marker subplots
for start_pos in day_starts_ticks:
    for ax in [ax1, ax2]:
        ax.axvline(x=start_pos, color='gray', linestyle='--', alpha=0.4, linewidth=1)

# Subplot 1: KDE density plot for each split
for split, color in split_colors.items():
    split_frames = df_plot[df_plot["split"] == split]["global_frame_idx"]
    if not split_frames.empty:
        sns.kdeplot(x=split_frames, ax=ax1, color=color, fill=True, alpha=0.1, linewidth=1.5, label=split)

ax1.set_title("Temporal Density and Distribution of Labeled Frames Across Dataset Splits", fontsize=13)
ax1.set_ylabel("Label Distribution\n(Kernel Density)", fontsize=12)
ax1.grid(True, axis='x', linestyle=':', alpha=0.3)

# Subplot 2: Individual frame markers (vlines) on the y-axis
for split, y_val in split_y_map.items():
    split_frames = df_plot[df_plot["split"] == split][["global_frame_idx"]]
    ax2.vlines(split_frames, y_val - 0.45, y_val + 0.45, colors=split_colors[split], alpha=0.5, linewidth=1)

ax2.set_yticks(list(split_y_map.values()))
ax2.set_yticklabels(list(split_y_map.keys()))
ax2.set_ylabel("Splits", fontsize=12)
ax2.grid(True, axis='x', linestyle=':', alpha=0.3)

# Subplot 3: Light/Dark Cycle background
light_cycle_colors = {'light': 'yellow', 'dark': 'darkblue'}

for interval in cycle_intervals:
    color = light_cycle_colors.get(interval["cycle"])
    rect_width = interval["end"] - interval["start"]
    rect = plt.Rectangle((interval["start"], 0), rect_width, 1, facecolor=color, alpha=1, edgecolor='none')
    ax3.add_patch(rect)

# Draw boundary marker rectangles to prevent outlines on ribbon
for day in unique_days:
    day_intervals = [interval for interval in cycle_intervals if interval["date"] == day]
    if day_intervals:
        day_start = day_intervals[0]["start"]
        day_end = day_intervals[-1]["end"]
        day_width = day_end - day_start
        border_rect = plt.Rectangle((day_start, 0), day_width, 1, fill=False, edgecolor='none', linewidth=0, zorder=5)
        ax3.add_patch(border_rect)

ax3.set_ylim(0, 1)
ax3.set_yticks([])

# Configure X-axis to label corresponding start position of each Day
ax3.set_xticks(day_starts_ticks)
ax3.set_xticklabels(day_starts_labels, rotation=45, ha='right', fontsize=12)

# Set the x-axis limits to tightly fit the entire video inventory (up to Day 32)
ax1.set_xlim(0, total_global_frames)

# Adjust space between subplots
plt.subplots_adjust(hspace=0.01)

# Construct custom legend manually for the light cycle
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='yellow', edgecolor='none', alpha=1, label='Light Cycle'),
    Patch(facecolor='darkblue', edgecolor='none', alpha=1, label='Dark Cycle')
]

ax1.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=12)
ax3.legend(handles=legend_elements, title="Light Cycle", bbox_to_anchor=(1.01, -3), loc='lower left', fontsize=12, title_fontsize=12)

ax1.tick_params(axis='x', labelsize=12)
ax1.tick_params(axis='y', labelsize=12)
ax2.tick_params(axis='y', labelsize=12)
ax3.tick_params(axis='x', labelsize=12)

plt.tight_layout()
plt.show()


# Plot split distributions individually, split frames aligned to light cycle of full dataset
# ax1: Train KDE
# ax2: Val KDE
# ax3: Test KDE
# ax4: Vertical lines (vlines) for all splits
# ax5: Light/Dark Cycle background ribbon
fig, (ax1, ax2, ax3, ax4, ax5) = plt.subplots(
    5, 1, figsize=(25, 10), sharex=True,
    gridspec_kw={'height_ratios': [4, 4, 4, 8, 0.6]}
)

split_colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}
split_y_map = {"train": 2, "val": 1, "test": 0}

# Calculate day starts and transitions
day_starts_ticks = []
day_starts_labels = []
unique_days = df_inventory["date"].unique()

for day in unique_days:
    day_intervals = [interval for interval in cycle_intervals if interval["date"] == day]
    if day_intervals:
        day_start_idx = day_intervals[0]["start"]
        day_starts_ticks.append(day_start_idx)
        day_starts_labels.append(day)

# Draw thin vertical gray lines indicating the start of each day across the density and frame marker subplots
for start_pos in day_starts_ticks:
    for ax in [ax1, ax2, ax3, ax4]:
        ax.axvline(x=start_pos, color='gray', linestyle='--', alpha=0.4, linewidth=1)

# Subplots 1-3: Individual KDE plots
for split, ax in zip(["train", "val", "test"], [ax1, ax2, ax3]):
    split_frames = df_plot[df_plot["split"] == split]["global_frame_idx"]
    color = split_colors[split]
    if not split_frames.empty:
        sns.kdeplot(x=split_frames, ax=ax, color=color, fill=True, alpha=0.15, linewidth=1.5, label=f"{split.capitalize()} Split")
    ax.set_ylabel(f"{split.capitalize()}\nDensity", fontsize=11)
    ax.grid(True, axis='x', linestyle=':', alpha=0.3)
    ax.legend(loc='upper right', fontsize=11)

ax1.set_title("Temporal Density and Distribution of Labeled Frames Across Dataset Splits with Day Boundaries", fontsize=14)

# Subplot 4: Individual frame markers (vlines)
for split, y_val in split_y_map.items():
    split_frames = df_plot[df_plot["split"] == split]["global_frame_idx"]
    ax4.vlines(split_frames, y_val - 0.45, y_val + 0.45, colors=split_colors[split], alpha=0.5, linewidth=1)

ax4.set_yticks(list(split_y_map.values()))
ax4.set_yticklabels([s.capitalize() for s in split_y_map.keys()])
ax4.set_ylabel("Splits", fontsize=12)
ax4.grid(True, axis='x', linestyle=':', alpha=0.3)

# Subplot 5: Light/Dark Cycle background ribbon
light_cycle_colors = {'light': 'yellow', 'dark': 'darkblue'}

for interval in cycle_intervals:
    color = light_cycle_colors.get(interval["cycle"])
    rect_width = interval["end"] - interval["start"]
    rect = plt.Rectangle((interval["start"], 0), rect_width, 1, facecolor=color, alpha=1, edgecolor='none')
    ax5.add_patch(rect)

# Draw boundary marker rectangles to prevent outlines on ribbon
for day in unique_days:
    day_intervals = [interval for interval in cycle_intervals if interval["date"] == day]
    if day_intervals:
        day_start = day_intervals[0]["start"]
        day_end = day_intervals[-1]["end"]
        day_width = day_end - day_start
        border_rect = plt.Rectangle((day_start, 0), day_width, 1, fill=False, edgecolor='none', linewidth=0, zorder=5)
        ax5.add_patch(border_rect)

ax5.set_ylim(0, 1)
ax5.set_yticks([])

# Configure X-axis to label corresponding start position of each Day
ax5.set_xticks(day_starts_ticks)
ax5.set_xticklabels(day_starts_labels, rotation=45, ha='right', fontsize=12)

# Set the shared x-axis limits tightly to the entire video inventory (up to Day 32)
ax1.set_xlim(0, total_global_frames)

# Adjust space between subplots
plt.subplots_adjust(hspace=0.01)

# Custom Legend for Light/Dark Cycle
legend_elements = [
    Patch(facecolor='yellow', edgecolor='none', alpha=1, label='Light Cycle'),
    Patch(facecolor='darkblue', edgecolor='none', alpha=1, label='Dark Cycle')
]
ax5.legend(handles=legend_elements, title="Light Cycle", bbox_to_anchor=(1.01, -3), loc='lower left', fontsize=12, title_fontsize=12)

# Apply tick parameters
for ax in [ax1, ax2, ax3, ax4]:
    ax.tick_params(axis='x', which='both', bottom=False, top=False)
ax5.tick_params(axis='x', labelsize=12)

plt.tight_layout()
plt.show()
