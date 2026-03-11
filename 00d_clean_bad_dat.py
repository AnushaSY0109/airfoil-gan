    """
    00d_clean_bad_dat.py
    Checks all .dat files and removes ones that are malformed or unusable.
    """

    import os
    import numpy as np

    DAT_DIR = "/Users/anushayella/Downloads/uiuc_airfoils/raw_dat"

    bad_files = []
    good_files = []

    for fname in sorted(os.listdir(DAT_DIR)):
        if not fname.endswith('.dat'):
            continue

        fpath = os.path.join(DAT_DIR, fname)
        reason = None

        try:
            with open(fpath, 'r', errors='replace') as f:
                lines = f.readlines()

            # remove comment lines and blank lines
            data_lines = []
            for line in lines[1:]:  # skip header
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                data_lines.append(line)

            if len(data_lines) < 10:
                reason = f"too few points ({len(data_lines)})"
            else:
                coords = []
                for line in data_lines:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            x, y = float(parts[0]), float(parts[1])
                            coords.append((x, y))
                        except ValueError:
                            continue

                if len(coords) < 10:
                    reason = f"not enough numeric points ({len(coords)})"
                else:
                    xs = [c[0] for c in coords]
                    ys = [c[1] for c in coords]

                    # x must be between -0.1 and 1.1
                    if min(xs) < -0.1 or max(xs) > 1.1:
                        reason = f"x out of range [{min(xs):.2f}, {max(xs):.2f}]"

                    # y must be between -1.0 and 1.0
                    elif min(ys) < -1.0 or max(ys) > 1.0:
                        reason = f"y out of range [{min(ys):.2f}, {max(ys):.2f}]"

                    # must have both positive and negative y (upper and lower surface)
                    elif max(ys) < 0.001:
                        reason = "no upper surface (all y <= 0)"

                    # must have some spread in x
                    elif max(xs) - min(xs) < 0.5:
                        reason = f"x range too small ({max(xs)-min(xs):.2f})"

        except Exception as e:
            reason = f"read error: {e}"

        if reason:
            bad_files.append((fname, reason))
        else:
            good_files.append(fname)

    print(f"✅ Good files: {len(good_files)}")
    print(f"❌ Bad files:  {len(bad_files)}")

    if bad_files:
        print(f"\nBad files:")
        for fname, reason in bad_files:
            print(f"  {fname}: {reason}")

        answer = input(f"\nDelete {len(bad_files)} bad files? (yes/no): ").strip().lower()
        if answer == 'yes':
            for fname, _ in bad_files:
                os.remove(os.path.join(DAT_DIR, fname))
            print(f"🗑️  Deleted {len(bad_files)} bad files")
            print(f"✅ Remaining: {len(good_files)} good files")
        else:
            print("No files deleted.")
    else:
        print("\n🎉 All files look good!")