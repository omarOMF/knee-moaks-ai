"""The MOAKS regions on a real knee MRI, from the SPL Knee Atlas (no OAI data or model needed).

    git clone --depth 1 https://github.com/mhalle/spl-knee-atlas
    pip install pynrrd
    python examples/real_knee_regions.py spl-knee-atlas out/

Writes out/knee-moaks-regions-real-knee.html. The atlas is a real knee MRI with expert labels of
bones, cartilage, menisci, ligaments and Hoffa's fat pad (Richolt, Jakab, Kikinis; Surgical
Planning Laboratory, Brigham and Women's Hospital; 3D Slicer license). The MOAKS subregions are
derived from those labels geometrically:

* femur: medial/lateral at the notch (cruciate midline); trochlea / central / posterior by angle
  around each condyle, through the anterior and posterior meniscal margins (MOAKS's definition of
  the weight-bearing region), so a flexed knee is split correctly;
* tibia: plateaus from the tibial cartilage, subspinous between them, anterior/central/posterior
  thirds of each plateau;
* patella: medial and lateral halves.

Bone regions are the subchondral bone within 12 mm (femur) or 15 mm (tibia) of the cartilage,
plus the cartilage.
"""

import sys
from pathlib import Path

from kneemoaks_ai import atlas
from kneemoaks_ai.report import write_regions_report


def main(atlas_dir: str, out: str):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    a = atlas.load(Path(atlas_dir))
    f = write_regions_report(
        a["image"], a["regions"], out / "knee-moaks-regions-real-knee.html",
        {"patient_id": "SPL Knee Atlas", "series_description": "Real knee MRI (Harvard SPL, 3D Slicer license)",
         "knee_side": "Left"},
        atlas.SPACING,
        note="A real knee MRI (SPL Knee Atlas, Harvard Surgical Planning Lab) with the MOAKS subregions drawn from its "
             "expert anatomy labels. This is what the model learns to find on every scan before it grades. "
             "No grades are shown: this knee has no MOAKS read.",
    )
    print(f)


if __name__ == "__main__":
    main(*sys.argv[1:3])
