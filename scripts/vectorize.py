#!/usr/bin/env python3
"""Turn a raster logo into a clean vector master and render the matching PNG."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import shutil
import sys
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageOps, ImageCms
from scipy import ndimage as nd

sys.dont_write_bytecode = True

from matte import exterior_alpha, apply_opacity, uniform_island_opacities
from paint import paint_region
from regions import segment_regions
from shape import region_shape
from render_check import check_svg, validate_render, render, save_report


def open_input(path):
    with Image.open(path) as src:
        im=ImageOps.exif_transpose(src)
        alpha=im.convert('RGBA').getchannel('A')
        if im.info.get('icc_profile'):
            from io import BytesIO
            try:
                mode=im.mode if im.mode in ('RGB','CMYK','L','LAB') else 'RGB'
                color=ImageCms.profileToProfile(im.convert(mode),BytesIO(im.info['icc_profile']),
                                                ImageCms.createProfile('sRGB'),outputMode='RGB')
            except (OSError,ValueError,ImageCms.PyCMSError):
                color=im.convert('RGB')
        else:
            color=im.convert('RGB')
        color.putalpha(alpha)
        return color


def scaled(size,limit,only_down=False):
    if limit is None or (only_down and max(size)<=limit):
        return size
    return tuple(max(1,round(v*limit/max(size))) for v in size)


def restore_labels(labels,support):
    labels=np.asarray(labels,dtype=np.int32).copy()
    if labels.shape!=support.shape or np.any(labels<0):
        raise ValueError('Invalid label map.')
    labels[~support]=0
    holes=support & (labels==0)
    if holes.any():
        if not labels.any():
            raise ValueError('No regions were found. Inspect input alpha or select --background keep.')
        nearest=nd.distance_transform_edt(labels==0,return_distances=False,return_indices=True)
        labels[holes]=labels[tuple(nearest[:,holes])]
    return labels


def draw_art(defs, group, labels, support, rgb, tolerance, island_opacity):
    """Paint each silhouette once, then draw its enclosed layers from large to small."""
    index,count=nd.label(support,structure=np.ones((3,3),bool))
    boxes=nd.find_objects(index)
    modes=Counter()
    # Crop per island to keep large wordmarks and detached marks inexpensive.
    for number,bounds in enumerate(boxes,1):
        if bounds is None:
            continue
        y,x=bounds
        island=index[bounds]==number
        segment=labels[bounds]
        indices,areas=np.unique(segment[island],return_counts=True)
        if not len(indices):
            continue
        edge=island & ~nd.binary_erosion(np.pad(island,1))[1:-1,1:-1]
        # The enclosing background owns most exterior edge pixels. Break ties by area.
        winner=max(zip(indices,areas),key=lambda p:(np.sum((segment==p[0]) & edge),p[1]))[0]
        layer=ET.SubElement(group,'g',id=f'island-{number}',
                            transform=f'translate({x.start} {y.start})')
        if island_opacity and island_opacity.get(number,1.) < .999:
            layer.set("opacity", f"{island_opacity[number]:.6g}")
        base_geometry=region_shape(island,tolerance=tolerance)
        if base_geometry is None:
            continue
        local_rgb=rgb[bounds]
        def paint(mask,geometry,key):
            if geometry is None:
                return
            object_group=ET.SubElement(layer,'g',id=key+'-layer')
            mode=paint_region(object_group,defs,geometry,local_rgb,mask,key)
            modes[mode or 'paint']+=1
        layer_key=f'i{number}'
        paint(island & (segment==winner),base_geometry,layer_key+'-base')
        others=[]
        for label in indices:
            if label==winner:
                continue
            visible=island & (segment==label)
            cover=nd.binary_fill_holes(visible) & island
            others.append((int(cover.sum()),label,visible,cover))
        # Clip adjacent colors at the common outer edge. This also protects transparent counters.
        if others:
            clipping=ET.SubElement(defs,'clipPath',id=layer_key+'-outline',clipPathUnits='userSpaceOnUse')
            outline=ET.fromstring(ET.tostring(base_geometry))
            for att in ('id','fill','stroke','opacity','mask'):
                outline.attrib.pop(att,None)
            if outline.get('fill-rule'):
                outline.set('clip-rule',outline.get('fill-rule'))
            clipping.append(outline)
            layer=ET.SubElement(layer,'g', **{'clip-path':f'url(#{layer_key}-outline)'})
        for _,label,visible,cover in sorted(others,key=lambda r:-r[0]):
            paint(visible,region_shape(cover,tolerance=tolerance),layer_key+f'-r{label}')
    return count,dict(modes)


def make_svg(file,size,rgb,support,soft,opacity,labels,tolerance,title):
    h,w=support.shape
    width,height=size
    doc=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',version='1.1',width=str(width),
                   height=str(height),viewBox=f'0 0 {width} {height}', **{'color-interpolation':'sRGB'})
    ET.SubElement(doc,'title').text=title
    defs=ET.SubElement(doc,'defs')
    group=ET.SubElement(doc,'g',id='artwork',transform=f'scale({width/w:.10g} {height/h:.10g})')
    island_opacity=uniform_island_opacities(support,soft)
    apply_opacity(defs,group,support,None if island_opacity else soft,opacity)
    count,modes=draw_art(defs,group,labels,support,rgb,tolerance,island_opacity)
    ET.indent(doc,space='  ')
    ET.ElementTree(doc).write(file,encoding='UTF-8',xml_declaration=True)
    return count,modes


def positive(value):
    v=int(value)
    if v<1:
        raise argparse.ArgumentTypeError('Use a positive pixel count.')
    return v


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('--out',type=Path,required=True,help='Destination for the SVG and PNG')
    cli.add_argument('--review-dir',type=Path,help='Write preview, difference, labels and measurements here')
    cli.add_argument('--detail',choices=('simple','normal','fine'),default='normal')
    cli.add_argument('--trace-size',type=positive,help='Longest working edge; default 1600, or 2400 in fine mode')
    cli.add_argument('--long-edge',type=positive,help='PNG long edge in pixels; default input resolution')
    cli.add_argument('--background',default='auto',help='auto, keep, remove, or #rrggbb')
    cli.add_argument('--matte-holes',action='store_true',help='Also clear enclosed pixels matching a removed matte')
    cli.add_argument('--labels',type=Path,help='Optional integer/paletted label map: positive region IDs, 0 exterior')
    cli.add_argument('--from-svg',type=Path,help='Render and verify a manually refined SVG on the source canvas')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.review_dir:
        args.review_dir.mkdir(parents=True,exist_ok=True)
    base=args.input.stem+'-clean'
    destinations=[args.out/(base+ext) for ext in ('.svg','.png')]
    if any(p.resolve()==args.input.resolve() for p in destinations):
        raise ValueError('Choose a destination that keeps the input intact.')
    src=open_input(args.input)
    work=src.resize(scaled(src.size,args.trace_size or (2400 if args.detail=='fine' else 1600),True),
                    Image.Resampling.LANCZOS)
    original=np.asarray(work)
    rgb=original[...,:3]
    alpha,support,soft,opacity,matte=exterior_alpha(rgb,original[...,3],args.background,args.matte_holes)
    if not support.any():
        raise ValueError('No foreground after matte selection. Inspect the source or use --background keep.')
    target=Image.fromarray(np.dstack((rgb,alpha)))
    export_size=scaled(src.size,args.long_edge)
    report={'input_size':src.size,'analysis_size':work.size,'export_size':export_size,'matte':matte}
    with TemporaryDirectory(prefix='logo-',dir=args.out) as tmp:
        svg,png=(Path(tmp)/p.name for p in destinations)
        if args.from_svg:
            shutil.copyfile(args.from_svg,svg)
            xml=ET.parse(svg).getroot()
            try: box=[float(x) for x in xml.get('viewBox','').replace(',',' ').split()]
            except ValueError: box=[]
            if box!=[0,0,*src.size]:
                raise ValueError('The refined SVG must retain the original viewBox.')
        else:
            if args.labels:
                with Image.open(args.labels) as lab:
                    if lab.mode not in ('P','I','I;16','L','1'):
                        raise ValueError('Use an indexed or grayscale image for --labels; palette colors are only for display.')
                    if lab.size not in (work.size,src.size):
                        raise ValueError('Label map must match input or analysis dimensions.')
                    labels=np.array(lab.resize(work.size,Image.Resampling.NEAREST))
            else:
                labels=segment_regions(rgb,np.where(support,255,0).astype('uint8'),detail=args.detail)
            labels=restore_labels(labels,support)
            if args.review_dir:
                if labels.max()<=65535:
                    Image.fromarray(labels.astype('uint16')).save(args.review_dir/'labels.png')
            islands,modes=make_svg(svg,src.size,rgb,support,soft,opacity,labels,
                                   {'simple':.77,'normal':.45,'fine':.27}[args.detail],args.input.stem)
            report.update(islands=islands,paint_modes=modes)
        check_svg(svg)
        engine,depth=render(svg,png,export_size)
        report.update(renderer=engine,png_bits_per_channel=depth)
        report.update(validate_render(target,png,args.review_dir))
        for staged,dest in zip((svg,png),destinations):
            staged.replace(dest)
    report['files']=[str(f) for f in destinations]
    save_report(report,args.review_dir)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError) as exc:
        sys.exit(str(exc))
