#!/usr/bin/env python3
"""Build the combined stats.json for the v4 labels dataset upload.

Combines the three build stages' stats (labels kernel v2, MIAP rescue,
new-MIAP B1) + the merge stats + the measured eye-check results into one
stats.json for zainislamicstudio/faceblur-v4-person-upper-labels.
"""
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    kernel = load(os.path.join(DATA, "v4-labels", "stats.json"))
    rescue = load(os.path.join(DATA, "v4-rescue", "rescue_stats.json"))
    new = load(os.path.join(DATA, "v4-new-miap", "stats.json"))
    merge = load(os.path.join(DATA, "v4-final", "merge_stats.json"))

    kc, rc, nc = kernel["counters"], rescue["counters"], new["counters"]
    combined_counters = {
        "person_boxes_total":
            kc["person_boxes_total"] + rc["person_boxes_total"]
            + nc["person_boxes_total"],
        "dropped_depiction":
            kc["dropped_depiction"] + rc["dropped_depiction"]
            + nc["dropped_depiction"],
        "dropped_non_positive":
            kc["dropped_non_positive"] + rc["dropped_non_positive"]
            + nc["dropped_non_positive"],
        "dropped_degenerate":
            kc["dropped_degenerate"] + rc["dropped_degenerate"]
            + nc["dropped_degenerate"],
        "dropped_duplicate":
            kc["dropped_duplicate"] + rc["dropped_duplicate"]
            + nc["dropped_duplicate"],
        "kept_group":
            kc["kept_group"] + rc["kept_group"] + nc["kept_group"],
        "kept_occluded":
            kc["kept_occluded"] + rc["kept_occluded"] + nc["kept_occluded"],
        "kept_truncated":
            kc["kept_truncated"] + rc["kept_truncated"] + nc["kept_truncated"],
        "kept_inside":
            kc["kept_inside"] + rc["kept_inside"] + nc["kept_inside"],
        "face_anchored":
            kc["face_anchored"] + rc["face_anchored"] + nc["face_anchored"],
        "images_no_person_box":
            kc["images_no_person_box"] + rc["images_no_person_box"]
            + nc["images_no_person_box"],
        "images_no_valid_box":
            kc["images_no_valid_box"] + rc["images_no_valid_box"]
            + nc["images_no_valid_box"],
    }
    # Rescue boxes replace (not add to) 357 images' kernel boxes; the
    # counters above double-count those images' person boxes. Note it.
    stats = {
        "dataset": "zainislamicstudio/faceblur-v4-person-upper-labels",
        "version": "1.0",
        "seed": 44,
        "total_images": merge["total_images"],
        "total_boxes": merge["total_boxes"],
        "train_images": merge["train_images"],
        "train_boxes": merge["train_boxes"],
        "val_images": merge["val_images"],
        "val_boxes": merge["val_boxes"],
        "train_images_by_source": merge["train_images_by_source"],
        "val_images_by_source": merge["val_images_by_source"],
        "image_sources": {
            "oid_v1_40k": "OID V7 Person boxes; only 5,162/40,000 images "
                          "have them (OID partial annotation)",
            "miap_v3_additions_20k": "MIAP exhaustive person boxes; "
                                     "18,600/20,000 kept",
            "miap_rescue": "3,129 v1 images that are in MIAP (MIAP boxes "
                           "preferred over OID where both exist); "
                           "2,772 newly added, 357 replaced",
            "miap_new_37k": "35,322 fresh MIAP images (new dataset "
                            "faceblur-v4-person-images)",
        },
        "upper_part_rule": {
            "rule_version": "1.1",
            "frac_base": 0.35,
            "frac_truncated": 0.50,
            "face_margin_x_face_height": 0.5,
            "face_top_margin_x_face_height": 0.25,
            "width": "person box width, no expansion",
            "min_dim_px_at_384": 8.0,
            "description": "x = person box width; y_min = person.ymin "
                           "extended up to (min face ymin - 0.25*face h) "
                           "when a face inside starts higher; y_max = "
                           "ymin + frac*height extended down to (max face "
                           "ymax + 0.5*face h) when a face inside ends "
                           "lower, capped at person.ymax. Faces = OID "
                           "Human-face boxes for the same images (real "
                           "OID labels, anchors only).",
        },
        "filters": {
            "IsDepiction": "DROP (pictures of people)",
            "IsGroupOf": "KEEP (group upper part = heads of the group)",
            "IsOccluded": "KEEP",
            "IsTruncated": "KEEP, frac 0.50 instead of 0.35",
            "IsInsideOf": "KEEP",
            "degenerate_lt_8px_at_384": "DROP",
            "exact_duplicate_upper_boxes": "DROP",
            "images_with_0_valid_boxes": "DROP",
        },
        "counters_combined": combined_counters,
        "counters_note": "Rescue stage re-processed 357 images already "
                         "counted in the kernel stage (their boxes were "
                         "replaced, not added), so person_boxes_total "
                         "double-counts those images' person boxes "
                         "(~1,500). Final box counts above are exact.",
        "face_coverage_kernel_set": kernel["face_coverage"],
        "eye_check": {
            "round_1_rule_v1.0": {
                "renders": 29, "boxes": 202,
                "verdicts": "24 GOOD, 4 PARTIAL, 1 BAD",
                "precision": "198/202 = 98.0%",
                "finding": "face top cut off when the person box starts "
                           "below the head -> fixed by the v1.1 top anchor",
            },
            "round_2_rule_v1.1_merged_set": {
                "renders": 29, "boxes": 213,
                "verdicts": "23 GOOD, 5 PARTIAL, 1 BAD",
                "precision": "206/213 = 96.7%",
                "findings": "depiction boxes missed where the SOURCE "
                            "annotation lacks the IsDepiction flag "
                            "(framed photo, TV screen, stage projection, "
                            "museum poster, vintage photo); 1 legs-only "
                            "box on sky (head out of frame); 1 sign "
                            "instead of head (raised arms, no face box). "
                            "All are source-annotation limits, not rule "
                            "errors; no further rule change made.",
            },
            "renders": "data/v4-eye-check/ (round 1) + "
                        "data/v4-eye-check-final/ (round 2)",
        },
        "stages": {
            "labels_kernel_v2": {
                "images": kernel["train_images"] + kernel["val_images"],
                "boxes": kernel["train_boxes"] + kernel["val_boxes"],
            },
            "rescue": {
                "images": rescue["rescued_images"],
                "boxes": rescue["rescued_boxes"],
                "newly_added": rescue["newly_added_images"],
            },
            "new_miap": {
                "images": new["images"],
                "boxes": new["boxes"],
            },
        },
    }
    out = os.path.join(DATA, "v4-final", "stats.json")
    with open(out, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"wrote {out}")
    print(f"total: {stats['total_images']} images, "
          f"{stats['total_boxes']} boxes; train {stats['train_images']}/"
          f"{stats['train_boxes']}, val {stats['val_images']}/"
          f"{stats['val_boxes']}")


if __name__ == "__main__":
    main()
