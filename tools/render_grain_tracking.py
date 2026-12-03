"""Render selected slices from new or previously saved grain tracking results."""

import argparse
from contextlib import nullcontext
import csv
import colorsys
from itertools import combinations
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import GifImagePlugin, Image, ImageDraw, ImageFilter, ImageFont


BACKGROUND = (20, 26, 35)
UNLABELED = (187, 192, 199)
INK = (238, 242, 248)
SECONDARY = (177, 188, 203)
FIXED_COLORS = [BACKGROUND, UNLABELED, INK, SECONDARY]
PLANE_NORMAL = {"xy": "z", "xz": "y", "yz": "x"}


def orientation_color(channel):
    hue = (0.59 + channel * 0.61803398875) % 1
    saturation = (0.44, 0.62)[(channel // 7) % 2]
    brightness = (0.89, 0.76, 0.95)[(channel // 13) % 3]
    return tuple(round(255 * value) for value in colorsys.hsv_to_rgb(hue, saturation, brightness))


def draw_orientation_bar(draw, colors, left, top, width, columns, text, label):
    draw.text((left, top), "Orientation channel", fill=INK, font=text)
    draw.text((left + width, top + 2), "Gray = unlabeled", fill=SECONDARY,
              font=label, anchor="ra")
    entries = list(colors.items())
    for start in range(0, len(entries), columns):
        row = entries[start:start + columns]
        y = top + 27 + (start // columns) * 41
        for i, (channel, color) in enumerate(row):
            x0 = left + round(i * width / len(row))
            x1 = left + round((i + 1) * width / len(row))
            draw.rectangle((x0, y, x1 - 1, y + 11), fill=color)
            draw.text(((x0 + x1) / 2, y + 24), str(channel), fill=SECONDARY,
                      font=label, anchor="mm")


def make_gif_palette(colors):
    def blend(a, b, fraction):
        return tuple(round(x + (y - x) * fraction) for x, y in zip(a, b))

    channels = list(colors.values())
    palette = dict.fromkeys(FIXED_COLORS + channels)
    if len(palette) > 256:
        raise ValueError("too many orientation colors for GIF; use --format png")
    # Keep the exact orientation swatches and use the remaining palette for
    # antialiased text and the transitions at grain boundaries.
    for first in (*channels, BACKGROUND, SECONDARY):
        for fraction in (0.25, 0.5, 0.75):
            last = INK if first in (BACKGROUND, SECONDARY) else UNLABELED
            palette.setdefault(blend(first, last, fraction), None)
    for first, last in combinations(channels, 2):
        if len(palette) >= 256:
            break
        palette.setdefault(blend(first, last, 0.5), None)
    indexed = Image.new("P", (1, 1))
    indexed.putpalette([value for color in list(palette)[:256] for value in color])
    return indexed


def render_frame(section, grains, slice_caption, step, colors, pixels):
    height, width = section.shape
    scale = pixels / max(width, height)
    image_width = max(1, round(width * scale))
    image_height = max(1, round(height * scale))
    left, top = 20, 74
    canvas_width = max(image_width + 2 * left, 380)
    bar_width = canvas_width - 2 * left
    bar_columns = min(32, max(1, bar_width // 24))
    bar_rows = (len(colors) + bar_columns - 1) // bar_columns
    canvas_height = top + image_height + 55 + bar_rows * 41
    image = Image.new("RGB", (canvas_width, canvas_height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=23)
    text = ImageFont.load_default(size=16)
    label = ImageFont.load_default(size=14)
    draw.text((left, 13), "Grain tracking", fill=INK, font=title)

    ids, inverse, counts = np.unique(section, return_inverse=True, return_counts=True)
    swatches = np.array([colors[grains[int(i)]] if i else UNLABELED for i in ids], dtype=np.uint8)
    raster = Image.fromarray(swatches[inverse.reshape(section.shape)])
    # Smooth the painted image only. All IDs, annotations, and counts still
    # use the unchanged categorical slice.
    raster = raster.resize((image_width, image_height), Image.Resampling.BILINEAR)
    raster = raster.filter(ImageFilter.GaussianBlur(min(1.25, 0.3 * scale)))
    image.paste(raster, (left, top))
    draw.text((left, 47), f"{slice_caption}  |  {np.count_nonzero(ids)} grains",
              fill=SECONDARY, font=label)
    draw.text((canvas_width - left, 20), f"STEP {step:04d}",
              fill=INK, font=label, anchor="ra")

    x_edges = np.rint(np.arange(width + 1) * image_width / width).astype(int) + left
    y_edges = np.rint(np.arange(height + 1) * image_height / height).astype(int) + top

    # Put each label on one of the grain's own pixels. Larger regions claim
    # their nearest-to-center positions first.
    occupied = []
    for j in np.argsort(-counts, kind="stable"):
        grain = int(ids[j])
        if grain == 0:
            continue
        ys, xs = np.where(section == grain)
        order = np.argsort((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2, kind="stable")
        name = f"#{grain}"
        for k in order:
            x, y = xs[k], ys[k]
            point = ((x_edges[x] + x_edges[x + 1]) / 2, (y_edges[y] + y_edges[y + 1]) / 2)
            box = draw.textbbox(point, name, font=label, anchor="mm", stroke_width=2)
            if all(box[2] < old[0] or box[0] > old[2] or box[3] < old[1] or box[1] > old[3]
                   for old in occupied):
                draw.text(point, name, font=label, anchor="mm", fill=INK,
                          stroke_width=2, stroke_fill=BACKGROUND)
                occupied.append(box)
                break

    draw_orientation_bar(draw, colors, left, top + image_height + 15, bar_width,
                         bar_columns, text, label)
    return image, ids, counts


def read_grain_orientations(tracking):
    grains_by_step = {}
    with (tracking / "grains.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            grains_by_step.setdefault(int(row["step"]), {})[int(row["grain_id"])] = int(
                row["orientation"])
    channels = sorted({channel for grains in grains_by_step.values() for channel in grains.values()})
    colors = {channel: orientation_color(channel) for channel in channels}
    return grains_by_step, colors


def slice_frames(directory):
    with (directory / "slice_frames.csv").open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            step = int(row["step"])
            shape = (int(row["height"]), int(row["width"]))
            section = np.fromfile(directory / f"slice_ids_{step:08d}.i64", dtype="<i8")
            yield step, row["time"], section.reshape(shape)


def volume_slices(directory, section_spec):
    plane, index = section_spec
    axis = {"xy": 0, "xz": 1, "yz": 2}[plane]
    selection = tuple(index if i == axis else slice(None) for i in range(3))
    with (directory / "volume_frames.csv").open(newline="") as manifest:
        for row in csv.DictReader(manifest):
            step = int(row["step"])
            shape = tuple(int(row[key]) for key in ("nz", "ny", "nx"))
            if index >= shape[axis]:
                raise ValueError(f"slice {plane}:{index} is outside the saved grid")
            path = directory / f"grain_ids_{step:08d}.i64"
            if path.stat().st_size != 8 * shape[0] * shape[1] * shape[2]:
                raise ValueError(f"wrong volume size: {path}")
            volume = np.memmap(path, dtype="<i8", mode="r", shape=shape)
            section = volume[selection].copy()
            del volume
            yield step, row["time"], section


def render_report(sections, report, args, section_spec, grains_by_step, colors):
    plane, index = section_spec
    write_png = args.format in ("png", "both")
    write_gif = args.format in ("gif", "both")
    frames = report / "frames"
    if write_png:
        frames.mkdir()
    gif_palette = make_gif_palette(colors) if write_gif else None

    gif_file = (report / "grain_tracking.gif").open("wb") if write_gif else nullcontext(None)
    frame_count = 0
    with (report / "slice_frames.csv").open("w", newline="") as manifest, \
         (report / "slice_grains.csv").open("w", newline="") as table, gif_file as gif:
        frame_rows = csv.writer(manifest)
        frame_rows.writerow(["step", "time", "width", "height"])
        rows = csv.writer(table)
        rows.writerow(["step", "time", "grain_id", "orientation", "slice_voxels"])
        for step, time, section in sections:
            height, width = section.shape
            frame_rows.writerow([step, time, width, height])
            grains = grains_by_step.get(step, {})
            caption = f"{plane.upper()} slice  {PLANE_NORMAL[plane]} = {index}"
            image, ids, counts = render_frame(section[::-1], grains, caption,
                                             step, colors, args.pixels)
            for grain, count in zip(ids, counts):
                if grain:
                    rows.writerow([step, time, grain, grains[int(grain)], count])
            if write_png:
                image.save(frames / f"step_{step:08d}.png")
            if gif is not None:
                indexed = image.quantize(palette=gif_palette, dither=Image.Dither.NONE)
                if frame_count == 0:
                    header, _ = GifImagePlugin.getheader(indexed, info={"loop": 0, "optimize": False})
                    gif.writelines(header)
                gif.writelines(GifImagePlugin.getdata(indexed, duration=args.duration_ms))
            frame_count += 1
        if not frame_count:
            raise ValueError("the tracking input contains no saved frames")
        if gif is not None:
            gif.write(b";")
    return frame_count


def slice_arg(value):
    plane, _, layer = value.partition(":")
    if plane not in PLANE_NORMAL or not layer.isascii() or not layer.isdecimal():
        raise argparse.ArgumentTypeError("expected xy:INDEX, xz:INDEX, or yz:INDEX")
    return plane, int(layer)


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="solver output or saved 3D tracking directory")
    parser.add_argument("output_dir", type=Path, help="new directory for images and CSVs")
    parser.add_argument("--analyzer", help="CUDA analyzer path or command (default phasefield_grains)")
    parser.add_argument("--from-tracking", action="store_true",
                        help="read an existing 3D tracking directory without running the analyzer")
    parser.add_argument("--plane", choices=PLANE_NORMAL, help="plane for a single slice (default xy)")
    parser.add_argument("--index", type=int, help="zero-based layer of a single slice")
    parser.add_argument("--slice", type=slice_arg, action="append", metavar="PLANE:INDEX",
                        help="select a slice; repeat for multiple slices")
    parser.add_argument("--format", choices=("png", "gif", "both"), default="both")
    parser.add_argument("--pixels", type=int, default=760, help="length of the longest slice axis")
    parser.add_argument("--duration-ms", type=int, default=180, help="GIF time per saved frame")
    parser.add_argument("--min-eta", type=float, help="dominant amplitude threshold")
    parser.add_argument("--min-voxels", type=int, help="minimum grain size")
    parser.add_argument("--min-overlap", type=int, help="minimum overlap to link adjacent frames")
    args = parser.parse_args()
    if args.slice and (args.index is not None or args.plane is not None):
        parser.error("use --slice or --plane/--index")
    if not args.slice and (args.index is None or args.index < 0):
        parser.error("provide --slice or a nonnegative --index")
    if args.pixels <= 0 or args.duration_ms < 10:
        parser.error("require pixels > 0 and duration-ms >= 10")
    slices = args.slice or [(args.plane or "xy", args.index)]
    if len(set(slices)) != len(slices):
        parser.error("duplicate slices")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    if not args.output_dir.parent.is_dir():
        parser.error(f"output parent does not exist: {args.output_dir.parent}")

    executable = None
    if args.from_tracking:
        if any(x is not None for x in (args.analyzer, args.min_eta, args.min_voxels, args.min_overlap)):
            parser.error("analyzer and threshold options apply only when starting new tracking")
        if not (args.run_dir / "volume_frames.csv").is_file():
            parser.error("--from-tracking requires a directory exported with --export-steps all")
    else:
        executable = shutil.which(args.analyzer or "phasefield_grains")
        if not executable:
            parser.error(f"cannot find CUDA analyzer: {args.analyzer or 'phasefield_grains'}")
    return args, slices, executable


def run_tracking(executable, args, slices, directory):
    command = [executable, "track", str(args.run_dir), str(directory)]
    for plane, index in slices:
        command.extend(["--export-slice", f"{plane}:{index}"])
    for option, value in (("--min-eta", args.min_eta), ("--min-voxels", args.min_voxels),
                          ("--min-overlap", args.min_overlap)):
        if value is not None:
            command.extend([option, str(value)])
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def render_selected_slices(tracking, report, args, slices):
    report.mkdir()
    grains_by_step, colors = read_grain_orientations(tracking)
    for plane, index in slices:
        section = f"{plane}_{index}"
        source = tracking if len(slices) == 1 else tracking / section
        dest = report if len(slices) == 1 else report / section
        dest.mkdir(exist_ok=True)
        if args.from_tracking:
            frames = volume_slices(tracking, (plane, index))
        else:
            frames = slice_frames(source)
        frame_count = render_report(frames, dest, args, (plane, index), grains_by_step, colors)
    for name in ("grains.csv", "events.csv"):
        shutil.copyfile(tracking / name, report / name)
    parameters = tracking / "tracking_parameters.txt"
    if parameters.is_file():
        shutil.copyfile(parameters, report / parameters.name)
    return frame_count


def main():
    args, slices, executable = parse_options()
    try:
        with tempfile.TemporaryDirectory(prefix=".grain-tracking-", dir=args.output_dir.parent) as work:
            report = Path(work) / "report"
            tracking = args.run_dir if args.from_tracking else Path(work) / "tracking"
            if not args.from_tracking:
                run_tracking(executable, args, slices, tracking)
            frame_count = render_selected_slices(tracking, report, args, slices)
            report.rename(args.output_dir)
        print(f"Wrote {frame_count} saved frames for each of {len(slices)} slice(s) to {args.output_dir}")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Grain tracking render failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
