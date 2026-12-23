import umap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap




def plot_wsi_latent_umap(
    latent_df,
    out_path,
    color_by="event",    # "event", "center", or "center_event"
    id_col="bcr_patient_barcode"         # column holding TCGA-like IDs (TCGA-XX-YYYY...)
):
    df = latent_df.copy()

    # ---------------------------------------------------------
    # 1. Infer medical center from TCGA ID if needed
    #    TCGA-XX-YYYY -> center code "XX"
    # ---------------------------------------------------------
    if "center" not in df.columns:
        if id_col not in df.columns:
            raise ValueError(
                f"Column '{id_col}' not found in latent_df; "
                "cannot infer medical center. Pass a different id_col or "
                "precompute df['center'] yourself."
            )
        df["center"] = df[id_col].astype(str).str.split("-").str[1].fillna("UNK")

    # ---------------------------------------------------------
    # 2. Pick feature columns (all numeric, excluding meta)
    # ---------------------------------------------------------
    meta_cols = {"time", "event", "split", "center", id_col}
    feat_cols = [
        c for c in df.columns
        if c not in meta_cols and np.issubdtype(df[c].dtype, np.number)
    ]

    # ---------------------------------------------------------
    # 3. Fit UMAP on trainval only, transform test
    # ---------------------------------------------------------
    X_train = df[df["split"] == "trainval"][feat_cols].values
    X_test  = df[df["split"] == "test"][feat_cols].values

    reducer = umap.UMAP(n_components=2, random_state=42)
    X_train_2d = reducer.fit_transform(X_train)
    X_test_2d  = reducer.transform(X_test)

    df.loc[df["split"] == "trainval", ["umap1", "umap2"]] = X_train_2d
    df.loc[df["split"] == "test",     ["umap1", "umap2"]] = X_test_2d

    # ---------------------------------------------------------
    # 4. Plot depending on color_by mode
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))

    if color_by == "event":
        # Original behaviour: continuous/2-valued colorbar for event
        for split, marker in [("trainval", "o"), ("test", "^")]:
            sub = df[df["split"] == split]
            sc = ax.scatter(
                sub["umap1"],
                sub["umap2"],
                c=sub["event"],
                alpha=0.8,
                s=20,
                marker=marker,
                label=split,
            )
        ax.legend()
        ax.set_title("WSI encoder UMAP colored by event")
        cbar = fig.colorbar(sc, ax=ax, label="event")

    elif color_by == "center":
        # Color by center (categorical), different marker for split
        centers = sorted(df["center"].unique())
        cmap = get_cmap("tab20")
        color_map = {
            center: cmap(i % cmap.N) for i, center in enumerate(centers)
        }

        for split, marker in [("trainval", "o"), ("test", "^")]:
            sub = df[df["split"] == split]
            for center in centers:
                sub_c = sub[sub["center"] == center]
                if len(sub_c) == 0:
                    continue
                ax.scatter(
                    sub_c["umap1"],
                    sub_c["umap2"],
                    color=color_map[center],
                    alpha=0.8,
                    s=20,
                    marker=marker,
                    label=f"{center} ({split})",
                )

        # Avoid duplicate legend entries
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize="small", bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.set_title("WSI encoder UMAP colored by medical center")

    elif color_by == "center_event":
        # Color by center, marker by event (0/1)
        centers = sorted(df["center"].unique())
        cmap = get_cmap("tab20")
        color_map = {
            center: cmap(i % cmap.N) for i, center in enumerate(centers)
        }

        marker_map = {0: "o", 1: "^"}  # censored vs event

        for center in centers:
            for event_val in [0, 1]:
                sub = df[(df["center"] == center) & (df["event"] == event_val)]
                if len(sub) == 0:
                    continue
                label = f"{center}, event={event_val}"
                ax.scatter(
                    sub["umap1"],
                    sub["umap2"],
                    color=color_map[center],
                    alpha=0.8,
                    s=20,
                    marker=marker_map[event_val],
                    label=label,
                )

        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize="small", bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.set_title("WSI encoder UMAP – color: center, marker: event")

    else:
        raise ValueError("color_by must be 'event', 'center', or 'center_event'")

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return df  # now with 'center', 'umap1', 'umap2'



# def plot_wsi_latent_umap(latent_df, out_path, color_by="event"):
#     feat_cols = [c for c in latent_df.columns if isinstance(c, int) or c not in ["time", "event", "split"]]

#     X_train = latent_df[latent_df["split"] == "trainval"][feat_cols].values
#     X_test  = latent_df[latent_df["split"] == "test"][feat_cols].values

#     reducer = umap.UMAP(n_components=2, random_state=42)
#     X_train_2d = reducer.fit_transform(X_train)   # fit on trainval ONLY
#     X_test_2d  = reducer.transform(X_test)

#     latent_df.loc[latent_df["split"] == "trainval", ["umap1", "umap2"]] = X_train_2d
#     latent_df.loc[latent_df["split"] == "test",     ["umap1", "umap2"]] = X_test_2d

#     fig, ax = plt.subplots(figsize=(6, 5))
#     for split, marker in [("trainval", "o"), ("test", "^")]:
#         sub = latent_df[latent_df["split"] == split]
#         sc = ax.scatter(sub["umap1"], sub["umap2"],
#                         c=sub[color_by], alpha=0.8, s=20, marker=marker, label=split)
#     ax.legend()
#     ax.set_title(f"WSI encoder UMAP colored by {color_by}")
#     fig.colorbar(sc, ax=ax, label=color_by)
#     fig.savefig(out_path, dpi=300, bbox_inches="tight")



def run_umap(data, labels=None, n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, title="UMAP Projection",return_plot=True):
    """
    Applies UMAP to the input data and returns a DataFrame of the reduced dimensions and optionally a plot.

    Parameters:
        data (array-like): The input data (DataFrame or NumPy array).
        labels (array-like): Optional, labels for coloring the plot.
        n_neighbors (int): Number of neighbors for UMAP.
        min_dist (float): Minimum distance between embedded points.
        n_components (int): Number of dimensions for UMAP projection.
        random_state (int): Random seed for reproducibility.
        return_plot (bool): Whether to show the plot.

    Returns:
        umap_df (DataFrame): DataFrame containing UMAP-reduced dimensions.
        fig (matplotlib Figure): The plot figure object (or None if return_plot is False).
    """
    reducer = umap.UMAP(n_neighbors=n_neighbors, 
                        min_dist=min_dist, 
                        n_components=n_components, 
                        random_state=random_state)
    
    embedding = reducer.fit_transform(data)
    
    columns = [f"UMAP_{i+1}" for i in range(n_components)]
    umap_df = pd.DataFrame(embedding, columns=columns)
    
    if labels is not None:
        umap_df['label'] = labels

    # Color map for binary labels: 0 -> blue, 1 -> orange
    color_map = {0: '#1f77b4', 1: '#ff7f0e'}
    label_names = np.unique(labels)
    colors = [color_map[label] for label in labels]

    fig = None
    if return_plot:
        if n_components == 2:
            fig, ax = plt.subplots(figsize=(8, 6))
            for lbl in label_names:
                idx = labels == lbl
                ax.scatter(umap_df.loc[idx, "UMAP_1"], umap_df.loc[idx, "UMAP_2"],
                            c=color_map[lbl], label=f"Event: {lbl}", s=10)
            ax.set_title("UMAP Projection (2D)")
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
            ax.legend()

        elif n_components == 3:
            fig = plt.figure(figsize=(10, 7))
            ax = fig.add_subplot(111, projection='3d')
            for lbl in label_names:
                idx = labels == lbl
                ax.scatter(
                    umap_df.loc[idx, "UMAP_1"],
                    umap_df.loc[idx, "UMAP_2"],
                    umap_df.loc[idx, "UMAP_3"],
                    c=color_map[lbl], label=f"Event: {lbl}", s=10
                )
            ax.set_title("UMAP Projection (3D)")
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
            ax.set_zlabel("UMAP 3")
            ax.legend()
        plt.suptitle(title=title, fontsize=16)
        plt.tight_layout()

    return umap_df, fig