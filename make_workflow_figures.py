"""Create Figure 1 (Workflow) and Figure 2 (SDLC) for multi-object waste + XAI proposal."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np

OUT = Path(r"d:\Paper\Assets")
OUT.mkdir(exist_ok=True)


def rounded_box(ax, x, y, w, h, facecolor, edgecolor="#2c3e50", lw=1.5, radius=0.1):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
    )
    ax.add_patch(box)
    return box


def add_text(ax, x, y, lines, fontsize=9, color="#1a1a1a", weight="bold"):
    ax.text(
        x,
        y,
        "\n".join(lines),
        ha="center",
        va="center",
        fontsize=fontsize,
        color=color,
        fontweight=weight,
        linespacing=1.3,
        fontfamily="DejaVu Sans",
    )


def make_workflow():
    """Two-row clear workflow: detection -> count/classify -> explain -> output."""
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=180)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        7,
        5.85,
        "Figure 1: Workflow Diagram — Multi-Object Waste Detection & Explainable Classification",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        fontfamily="DejaVu Sans",
    )

    # Row 1: main pipeline
    row1 = [
        ("1. Upload Image", "Photo with one or\nmany waste items", "#D6EAF8"),
        ("2. Detect Objects", "YOLO finds each\nwaste with a box", "#D5F5E3"),
        ("3. Count Waste", "Total objects =\nnumber of boxes", "#FCF3CF"),
        ("4. Classify Each", "CNN labels every\ncropped object", "#FADBD8"),
        ("5. Explain (XAI)", "Grad-CAM heatmap\nper detected item", "#E8DAEF"),
    ]

    box_w, box_h = 2.2, 1.45
    y1 = 3.55
    start_x = 0.4
    gap = 0.4
    centers = []

    for i, (title, sub, color) in enumerate(row1):
        x = start_x + i * (box_w + gap)
        rounded_box(ax, x, y1, box_w, box_h, color, radius=0.12)
        add_text(ax, x + box_w / 2, y1 + box_h / 2 + 0.28, [title], fontsize=10)
        add_text(
            ax,
            x + box_w / 2,
            y1 + box_h / 2 - 0.28,
            sub.split("\n"),
            fontsize=8,
            weight="normal",
            color="#333333",
        )
        centers.append((x, y1 + box_h / 2, x + box_w))

    for i in range(len(row1) - 1):
        ax.annotate(
            "",
            xy=(centers[i + 1][0] - 0.02, centers[i][1]),
            xytext=(centers[i][2] + 0.02, centers[i][1]),
            arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=2.2),
        )

    # Arrow down to final output
    mid_x = 7.0
    ax.annotate(
        "",
        xy=(mid_x, 2.35),
        xytext=(mid_x, 3.45),
        arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=2.2),
    )

    # Final output wide box
    out_w, out_h = 10.5, 1.55
    out_x = (14 - out_w) / 2
    out_y = 0.55
    rounded_box(ax, out_x, out_y, out_w, out_h, "#D5F5E3", edgecolor="#1e8449", lw=2, radius=0.12)
    add_text(
        ax,
        7,
        out_y + out_h / 2 + 0.35,
        ["6. Final Result on Screen"],
        fontsize=11,
    )
    add_text(
        ax,
        7,
        out_y + out_h / 2 - 0.25,
        [
            "Annotated image with bounding boxes  |  Waste count  |  Class of each item",
            "Confidence scores  |  Grad-CAM explanation for selected objects",
        ],
        fontsize=8.5,
        weight="normal",
        color="#1e4d2b",
    )

    # Side note for classes
    ax.text(
        7,
        5.35,
        "Classes: Cardboard · Glass · Metal · Paper · Plastic · Trash",
        ha="center",
        va="center",
        fontsize=9,
        color="#555555",
        fontfamily="DejaVu Sans",
        style="italic",
    )

    path = OUT / "Figure1_Workflow_Diagram.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white", pad_inches=0.15)
    plt.close(fig)
    print("Saved", path)
    return path


def make_sdlc():
    fig, ax = plt.subplots(figsize=(8.2, 8.2), dpi=180)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ring = Circle((0, 0), 0.92, fill=False, edgecolor="#5dade2", lw=14, alpha=0.35)
    ax.add_patch(ring)
    ring2 = Circle((0, 0), 0.92, fill=False, edgecolor="#3498db", lw=2.5, alpha=0.7)
    ax.add_patch(ring2)

    center = Circle((0, 0), 0.38, facecolor="#ebf5fb", edgecolor="#2980b9", lw=2)
    ax.add_patch(center)
    ax.text(
        0,
        0.06,
        "SDLC",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="#1a5276",
        fontfamily="DejaVu Sans",
    )
    ax.text(
        0,
        -0.12,
        "Software Development\nLife Cycle",
        ha="center",
        va="center",
        fontsize=8,
        color="#2874a6",
        fontfamily="DejaVu Sans",
    )

    stages = [
        ("Planning", "#e74c3c"),
        ("Analysis", "#f39c12"),
        ("Design", "#27ae60"),
        ("Development", "#2980b9"),
        ("Testing", "#8e44ad"),
        ("Deployment", "#16a085"),
        ("Maintenance", "#c0392b"),
    ]

    n = len(stages)
    radius = 0.92
    angles = [np.pi / 2 - i * (2 * np.pi / n) for i in range(n)]

    for (label, color), ang in zip(stages, angles):
        x = radius * np.cos(ang)
        y = radius * np.sin(ang)
        node = Circle((x, y), 0.13, facecolor="white", edgecolor=color, lw=2.5, zorder=5)
        ax.add_patch(node)
        inner = Circle((x, y), 0.055, facecolor=color, edgecolor=color, zorder=6)
        ax.add_patch(inner)
        lx = 1.18 * np.cos(ang)
        ly = 1.18 * np.sin(ang)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#2c3e50",
            fontfamily="DejaVu Sans",
            zorder=7,
        )
        ax.annotate(
            "",
            xy=(radius * np.cos(ang - 0.38), radius * np.sin(ang - 0.38)),
            xytext=(radius * np.cos(ang - 0.15), radius * np.sin(ang - 0.15)),
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=1.8,
                connectionstyle="arc3,rad=0.15",
            ),
            zorder=4,
        )

    ax.text(
        0,
        -1.28,
        "Figure 2: SDLC Process Diagram",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        fontfamily="DejaVu Sans",
    )

    path = OUT / "Figure2_SDLC_Diagram.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white", pad_inches=0.2)
    plt.close(fig)
    print("Saved", path)
    return path


if __name__ == "__main__":
    make_workflow()
    make_sdlc()
