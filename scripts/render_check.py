"""Render the delivered SVG and compare its appearance with the input."""
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import re
import shutil
import subprocess
import numpy as np
from PIL import Image, ImageDraw


def check_svg(path):
    data = path.read_text('utf-8')
    if '<!DOCTYPE' in data.upper() or '<!ENTITY' in data.upper():
        raise ValueError('Remove external declarations from the SVG.')
    doc = ET.fromstring(data)
    ids, links = set(), []
    graphic = False
    for n in doc.iter():
        tag = n.tag.split('}')[-1]
        if tag in {'image','script','foreignObject','feImage','style','feTurbulence'}:
            raise ValueError(f'Unexpected element in a clean standalone SVG: {tag}')
        graphic |= tag in {'path','rect','circle','ellipse','polygon','polyline','line'}
        if 'id' in n.attrib:
            if n.attrib['id'] in ids:
                raise ValueError(f'Duplicate SVG ID: {n.attrib["id"]}')
            ids.add(n.attrib['id'])
        for k,v in n.attrib.items():
            if k.split('}')[-1].lower().startswith('on'):
                raise ValueError('Unexpected event attribute.')
            if k.split('}')[-1] == 'href':
                if not v.startswith('#'):
                    raise ValueError('Expected an internal SVG reference.')
                links.append(v[1:])
            for ref in re.findall(r'url\(\s*([^)]*?)\s*\)',v):
                ref=ref.strip('"\'')
                if not ref.startswith('#'):
                    raise ValueError('Expected a local paint or clip reference.')
                links.append(ref[1:])
    if doc.tag.split('}')[-1]!='svg' or not doc.get('viewBox') or not graphic or set(links)-ids:
        raise ValueError('Missing SVG geometry, viewBox, or referenced definitions.')


def render(svg,png,size):
    w,h=map(str,size)
    if shutil.which('inkscape'):
        base=['inkscape',str(svg),'--export-type=png','--export-background-opacity=0',
              '--export-filename='+str(png),'--export-width='+w,'--export-height='+h]
        run=subprocess.run([*base,'--export-png-color-mode=RGBA_16','--export-png-use-dithering=false'],
                           capture_output=True,text=True)
        if run.returncode:
            subprocess.run(base,check=True,capture_output=True)
        name='Inkscape'
    elif shutil.which('rsvg-convert'):
        subprocess.run(['rsvg-convert','--width',w,'--height',h,'--output',str(png),str(svg)],check=True)
        name='librsvg'
    else:
        try:
            import cairosvg
        except (ImportError,OSError) as exc:
            raise RuntimeError('Install Inkscape or librsvg, or install CairoSVG plus its Cairo runtime.') from exc
        cairosvg.svg2png(url=str(svg),write_to=str(png),output_width=size[0],output_height=size[1])
        name='CairoSVG'
    with Image.open(png) as im:
        im.load()
        if im.size!=size:
            raise ValueError('PNG dimensions do not match the requested export.')
    depth=png.read_bytes()[:25][24]
    return name,depth


def composite(rgba,bg):
    alpha=rgba[...,3:4]/255.
    return rgba[...,:3]*alpha+bg*(1-alpha)


def validate_render(reference,raster,qa_dir=None):
    with Image.open(raster) as im:
        result=im.convert('RGBA').resize(reference.size,Image.Resampling.LANCZOS)
    first=np.asarray(reference).astype(np.float32)
    last=np.asarray(result).astype(np.float32)
    f=first[...,3]>12
    l=last[...,3]>12
    union=f|l
    if not l.any():
        raise ValueError('The SVG rendered blank.')
    diffs=[]
    for bg in (0.,255.):
        d=np.abs(composite(first,bg)-composite(last,bg))
        diffs.append({'background':'black' if bg==0 else 'white',
                      'mean_channel_error_255':round(float(d[union].mean()),2),
                      'p95_channel_error_255':round(float(np.percentile(d[union],95)),2)})
    overlap=round(float((f&l).sum()/max(1,union.sum())),5)
    # Render art at two backgrounds and manageable zoom; retain an amplified native-plane difference.
    if qa_dir:
        qa_dir.mkdir(parents=True,exist_ok=True)
        thumbs=[]
        for bg in (255,24):
            pair=[]
            for im in (reference,result):
                frame=Image.new('RGBA',im.size,(bg,bg,bg,255))
                frame.alpha_composite(im)
                frame.thumbnail((480,480),Image.Resampling.LANCZOS)
                pair.append(frame.convert('RGB'))
            thumbs.append(pair)
        w,h=thumbs[0][0].size
        sheet=Image.new('RGB',(2*w,2*h+23),'#555555')
        draw=ImageDraw.Draw(sheet)
        draw.text((3,3),'Input with selected matte', fill='white')
        draw.text((w+3,3),'Rendered SVG',fill='white')
        for row,pair in enumerate(thumbs):
            for col,im in enumerate(pair):
                sheet.paste(im,(col*w,23+row*h))
        sheet.save(qa_dir/'comparison.png')
        amplified=np.maximum(np.abs(composite(first,0)-composite(last,0)),np.abs(composite(first,255)-composite(last,255)))
        Image.fromarray(np.clip(amplified*4,0,255).astype('uint8')).save(qa_dir/'difference.png')
    return {'alpha_overlap':overlap,'appearance':diffs}


def save_report(report,qa_dir):
    if qa_dir:
        (qa_dir/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
