# Figure 1 (study design) as a Word file built from native, editable Word shapes (one group).
# Used by s14_figures.py; can also be run on its own: python fig1_design_docx.py [output.docx]
# The figure is a schematic: it uses no data. Black only; the 90% interval band is light grey.
# Coordinates are in points on a 451 x 254 pt canvas (6.26 in wide: A4 text width).
import zipfile, sys
from xml.sax.saxutils import escape

EMU = 12700
W, H = 451, 254
FONT = 'Times New Roman'
# black only; the interval band is a light grey tint
C = dict(ink='000000', grey='000000', time='000000', emg='000000', rate='000000', both='000000',
         body='000000', band='D9D9D9', white='FFFFFF')

_id = [10]
def nid():
    _id[0] += 1
    return _id[0]

def run(text, size=8, bold=False, italic=False, color=C['ink']):
    rpr = (f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:cs="{FONT}"/>' + ('<w:b/>' if bold else '')
           + ('<w:i/>' if italic else '') + f'<w:color w:val="{color}"/>'
           + f'<w:sz w:val="{int(size*2)}"/><w:szCs w:val="{int(size*2)}"/>')
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'

def para(runs, align='center'):
    return (f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="228" w:lineRule="auto"/>'
            f'<w:jc w:val="{align}"/></w:pPr>{"".join(runs)}</w:p>')

def fill_xml(fill):
    return f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else '<a:noFill/>'

def line_xml(color, lw, dash=None, head=None, tail=None):
    if not color:
        return '<a:ln><a:noFill/></a:ln>'
    s = f'<a:ln w="{int(lw*EMU)}" cap="rnd"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
    if dash:
        s += f'<a:prstDash val="{dash}"/>'
    s += '<a:round/>'
    if head:
        s += f'<a:headEnd type="{head}" w="med" len="med"/>'
    if tail:
        s += f'<a:tailEnd type="{tail}" w="med" len="med"/>'
    return s + '</a:ln>'

def shape(x, y, w, h, geom='rect', fill=None, line=None, lw=0.75, adj=None, paras=None, anchor='ctr',
          ins=1.5, name=None, rot=0, flipH=False, flipV=False, path=None, dash=None, vert=None, conn=False,
          head=None, tail=None):
    i = nid()
    name = name or f'Shape {i}'
    xf = f'<a:xfrm{f" rot={chr(34)}{int(rot*60000)}{chr(34)}" if rot else ""}' \
         f'{" flipH=\"1\"" if flipH else ""}{" flipV=\"1\"" if flipV else ""}>' \
         f'<a:off x="{int(x*EMU)}" y="{int(y*EMU)}"/><a:ext cx="{int(w*EMU)}" cy="{int(h*EMU)}"/></a:xfrm>'
    if path is not None:
        pw, ph, cmds, closed = path
        p = ''
        for k, (px, py) in enumerate(cmds):
            tag = 'moveTo' if k == 0 else 'lnTo'
            p += f'<a:{tag}><a:pt x="{int(px*EMU)}" y="{int(py*EMU)}"/></a:{tag}>'
        if closed:
            p += '<a:close/>'
        g = (f'<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="0" t="0" r="r" b="b"/>'
             f'<a:pathLst><a:path w="{int(pw*EMU)}" h="{int(ph*EMU)}"{"" if closed else " fill=\"none\""}>{p}'
             f'</a:path></a:pathLst></a:custGeom>')
    else:
        av = ''.join(f'<a:gd name="{k}" fmla="val {v}"/>' for k, v in (adj or {}).items())
        g = f'<a:prstGeom prst="{geom}"><a:avLst>{av}</a:avLst></a:prstGeom>'
    sppr = f'<wps:spPr>{xf}{g}{fill_xml(fill)}{line_xml(line, lw, dash, head, tail)}</wps:spPr>'
    cnv = '<wps:cNvCnPr/>' if conn else ('<wps:cNvSpPr txBox="1"/>' if paras and not fill and not line
                                        else '<wps:cNvSpPr/>')
    txbx = f'<wps:txbx><w:txbxContent>{"".join(paras)}</w:txbxContent></wps:txbx>' if paras else ''
    e = int(ins * EMU)
    body = (f'<wps:bodyPr rot="0" vert="{vert or "horz"}" wrap="square" lIns="{e}" tIns="{e}" rIns="{e}" '
            f'bIns="{e}" anchor="{anchor}" anchorCtr="0" upright="0"><a:noAutofit/></wps:bodyPr>')
    return f'<wps:wsp><wps:cNvPr id="{i}" name="{escape(name)}"/>{cnv}{sppr}{txbx}{body}</wps:wsp>'

def text(x, y, w, h, paras, anchor='ctr', name=None, vert=None):
    return shape(x, y, w, h, paras=paras, anchor=anchor, name=name, ins=0, vert=vert)

def seg(x1, y1, x2, y2, color=C['grey'], lw=0.9, tail=None, dash=None, name=None):
    return shape(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1), geom='line', line=color, lw=lw,
                 flipH=x2 < x1, flipV=y2 < y1, conn=True, tail=tail, dash=dash, name=name)

def arrow(x1, y1, x2, y2, color=C['grey'], lw=1.0, name=None):
    return seg(x1, y1, x2, y2, color, lw, tail='triangle', name=name)

def group(children, x, y, w, h, name):
    i = nid()
    xf = (f'<a:xfrm><a:off x="{int(x*EMU)}" y="{int(y*EMU)}"/><a:ext cx="{int(w*EMU)}" cy="{int(h*EMU)}"/>'
          f'<a:chOff x="{int(x*EMU)}" y="{int(y*EMU)}"/><a:chExt cx="{int(w*EMU)}" cy="{int(h*EMU)}"/></a:xfrm>')
    return (f'<wpg:grpSp><wpg:cNvPr id="{i}" name="{escape(name)}"/><wpg:cNvGrpSpPr/>'
            f'<wpg:grpSpPr>{xf}</wpg:grpSpPr>{"".join(children)}</wpg:grpSp>')

def person(cx, top, s=1.0, color=C['body'], name='Person'):
    """Pictogram of a standing person; cx = centre line, top = top of head, s = scale (1 = 100 pt tall)."""
    k = []
    k.append(shape(cx - 9*s, top, 18*s, 18*s, 'ellipse', fill=color, name=f'{name} head'))
    k.append(shape(cx - 10*s, top + 21*s, 20*s, 40*s, 'roundRect', fill=color, adj={'adj': 30000},
                   name=f'{name} body'))
    k.append(shape(cx - 9.5*s, top + 57*s, 8.5*s, 43*s, 'roundRect', fill=color, adj={'adj': 50000},
                   name=f'{name} left leg'))
    k.append(shape(cx + 1*s, top + 57*s, 8.5*s, 43*s, 'roundRect', fill=color, adj={'adj': 50000},
                   name=f'{name} right leg'))
    return k

def mini_person(cx, top, color, name, outline=False):
    f, l = (C['white'], C['ink']) if outline else (color, None)
    return [shape(cx - 3.2, top, 6.4, 6.4, 'ellipse', fill=f, line=l, lw=0.9, name=f'{name} head'),
            shape(cx - 4.2, top + 7.6, 8.4, 12, 'roundRect', fill=f, line=l, lw=0.9, adj={'adj': 40000},
                  name=f'{name} body')]

def build(out_path):
    """Write Figure 1 as a Word file whose drawing is made of native, editable shapes."""
    _id[0] = 10
    S = []   # all top-level children

    # ------------------------------------------------------------------ headings
    def heading(x, w, num, label):
        return text(x, 0, w, 14, [para([run(f'{num}  ', 9, True, color=C['grey']), run(label, 9, True)], 'left')],
                    name=f'Heading {num}')
    S.append(heading(0, 104, 1, 'Task'))
    S.append(heading(110, 92, 2, 'Signals, each second'))
    S.append(heading(222, 112, 3, 'Prediction methods'))
    S.append(heading(352, 99, 4, 'Output'))

    # ------------------------------------------------------------------ 1 person doing an arm task
    P = []
    P += person(38, 34, 1.06)
    # arm held forward at shoulder height, with a dumbbell
    P.append(shape(42, 59, 40, 9, 'roundRect', fill=C['body'], adj={'adj': 50000}, name='Arm'))
    P.append(shape(80, 61.5, 13, 4, 'rect', fill=C['ink'], name='Dumbbell handle'))
    P.append(shape(77.5, 54, 5, 19, 'roundRect', fill=C['white'], line=C['ink'], lw=1.2, adj={'adj': 30000}, name='Dumbbell plate 1'))
    P.append(shape(90.5, 54, 5, 19, 'roundRect', fill=C['white'], line=C['ink'], lw=1.2, adj={'adj': 30000}, name='Dumbbell plate 2'))
    # EMG electrode on the arm (blue) and a rating speech bubble (orange)
    P.append(shape(55, 59, 9, 9, 'ellipse', fill=C['white'], name='EMG electrode'))
    P.append(shape(57.5, 61.5, 4, 4, 'ellipse', fill=C['ink'], name='EMG electrode centre'))
    P.append(shape(58, 18, 30, 19, 'wedgeRoundRectCallout', fill=C['white'], line=C['rate'], lw=1.1,
                   adj={'adj1': -62000, 'adj2': 78000, 'adj3': 16667},
                   paras=[para([run('13', 9, True, color=C['rate'])])], ins=0, name='Rating bubble'))
    P.append(text(0, 150, 104, 28, [para([run('Arm task held or repeated', 8)]),
                                     para([run('until exhaustion', 8)])], name='Task label'))
    S.append(group(P, 0, 18, 104, 160, 'Person with EMG sensor and rating'))

    # ------------------------------------------------------------------ 2 signals
    ROW = {'time': 48, 'emg': 90, 'both': 132, 'rate': 174}
    BX, BW, BH = 110, 92, 32

    def signal_box(row, color, label_lines, icon, name):
        y = ROW[row] - BH / 2
        k = [shape(BX, y, BW, BH, 'roundRect', fill=C['white'], line=color, lw=1.1, adj={'adj': 18000},
                   name=f'{name} box')]
        k += icon(BX + 6, ROW[row])
        k.append(text(BX + 33, y + 2, BW - 36, BH - 4, [para([run(t, 8)], 'left') for t in label_lines],
                      name=f'{name} label'))
        return group(k, BX, y, BW, BH, name)

    def clock_icon(x, cy):
        return [shape(x + 2, cy - 10, 20, 20, 'ellipse', fill=C['white'], line=C['time'], lw=1.3, name='Clock face'),
                seg(x + 12, cy, x + 12, cy - 6.5, C['time'], 1.3, name='Clock hand 1'),
                seg(x + 12, cy, x + 17, cy + 2, C['time'], 1.3, name='Clock hand 2')]

    def emg_icon(x, cy):
        pts, amp = [], [0, 2, 1, 4, 3, 7, 5, 9, 6, 9, 5, 7, 3, 4, 1, 2, 0]
        for j, a in enumerate(amp):
            pts.append((j * 1.5, 10 + (a if j % 2 else -a)))
        return [shape(x, cy - 10, 24, 20, path=(24, 20, pts, False), line=C['emg'], lw=1.0, name='EMG trace')]

    def rate_icon(x, cy):
        return [shape(x + 1, cy - 10, 22, 16, 'wedgeRoundRectCallout', fill=C['white'], line=C['rate'], lw=1.1,
                      adj={'adj1': -30000, 'adj2': 85000, 'adj3': 16667},
                      paras=[para([run('13', 7.5, True, color=C['rate'])])], ins=0, name='Rating icon')]

    S.append(signal_box('time', C['time'], ['Elapsed time', 'and task'], clock_icon, 'Signal: time and task'))
    S.append(signal_box('emg', C['emg'], ['Muscle activity', '(surface EMG)'], emg_icon, 'Signal: EMG'))
    S.append(signal_box('rate', C['rate'], ['Self-rated', 'effort'], rate_icon, 'Signal: self-rated effort'))

    # ------------------------------------------------------------------ 3 methods
    MX, MW, MH = 226, 104, 32
    def method_box(row, color, title, codes, name):
        y = ROW[row] - MH / 2
        return shape(MX, y, MW, MH, 'roundRect', fill=C['white'], line=color, lw=1.4, adj={'adj': 18000},
                     paras=[para([run(title, 8, True, color=color if color != C['time'] else C['ink'])]),
                            para([run(codes, 8, color=C['ink'])])], name=name)
    S.append(method_box('time', C['time'], 'Time only', 'B0, B1, B2, M0', 'Methods: time only'))
    S.append(method_box('emg', C['emg'], 'Muscle activity', 'B3, M', 'Methods: EMG'))
    S.append(method_box('both', C['both'], 'Both signals', 'E5', 'Methods: both'))
    S.append(method_box('rate', C['rate'], 'Self-rated effort', 'B4', 'Methods: self-report'))

    # arrows from signals to methods (none cross)
    x0, x1 = BX + BW + 1, MX - 1
    S.append(arrow(x0, ROW['time'], x1, ROW['time'], C['time'], name='Arrow time'))
    S.append(arrow(x0, ROW['emg'], x1, ROW['emg'], C['emg'], name='Arrow EMG'))
    S.append(arrow(x0, ROW['rate'], x1, ROW['rate'], C['rate'], name='Arrow rating'))
    S.append(arrow(x0, ROW['emg'] + 9, x1, ROW['both'] - 7, C['both'], name='Arrow EMG to both'))
    S.append(arrow(x0, ROW['rate'] - 9, x1, ROW['both'] + 7, C['both'], name='Arrow rating to both'))

    # merge to output
    xm = MX + MW + 9
    for r in ROW.values():
        S.append(seg(MX + MW, r, xm, r, C['grey'], 1.0, name='Merge tick'))
    S.append(seg(xm, ROW['time'], xm, ROW['rate'], C['grey'], 1.0, name='Merge line'))
    ymid = (ROW['emg'] + ROW['both']) / 2
    S.append(arrow(xm, ymid, 352, ymid, C['grey'], 1.0, name='Arrow to output'))

    # ------------------------------------------------------------------ 4 output: remaining time with interval
    OX, OY, OW, OH = 353, 30, 98, 162
    O = [shape(OX, OY, OW, OH, 'roundRect', fill=C['white'], line=C['grey'], lw=1.1, adj={'adj': 8000},
               name='Output box')]
    O.append(text(OX + 3, OY + 4, OW - 6, 24, [para([run('Remaining time to', 8, True)]),
                                               para([run('exhaustion', 8, True)])], name='Output title'))
    ax0, ay0, ax1, ay1 = OX + 10, OY + 34, OX + OW - 6, OY + 104   # plot area
    # 90% interval band, narrowing towards exhaustion
    up = [(0, 4), (20, 14), (40, 26), (60, 40), (74, 70)]
    lo = [(74, 70), (60, 66), (40, 62), (20, 56), (0, 50)]
    band = [(px, py) for px, py in up] + lo
    O.append(shape(ax0, ay0, 74, 70, path=(74, 70, band, True), fill=C['band'], name='90% interval band'))
    # true remaining time (dashed) and running prediction (solid)
    O.append(seg(ax0, ay0 + 22, ax0 + 74, ay0 + 70, C['ink'], 1.1, dash='dash', name='True remaining time'))
    pred = [(0, 27), (10, 30), (20, 35), (30, 41), (40, 44), (50, 50), (60, 54), (67, 61), (74, 70)]
    O.append(shape(ax0, ay0, 74, 70, path=(74, 70, pred, False), line=C['ink'], lw=1.5, name='Prediction'))
    # axes
    O.append(arrow(ax0, ay1, ax0, ay0 - 4, C['grey'], 0.9, name='Y axis'))
    O.append(arrow(ax0, ay1, ax1, ay1, C['grey'], 0.9, name='X axis'))
    O.append(text(ax0, ay1 + 1, ax1 - ax0, 10, [para([run('time', 7, italic=True, color=C['grey'])], 'right')],
                  name='X axis label'))
    # legend
    ly = ay1 + 15
    O.append(seg(OX + 8, ly + 4, OX + 20, ly + 4, C['ink'], 1.5, name='Legend prediction line'))
    O.append(text(OX + 23, ly - 1, 70, 10, [para([run('prediction', 7)], 'left')], name='Legend prediction'))
    O.append(shape(OX + 8, ly + 11, 12, 7, 'rect', fill=C['band'], name='Legend band'))
    O.append(text(OX + 23, ly + 10, 70, 10, [para([run('90% interval', 7)], 'left')], name='Legend interval'))
    O.append(seg(OX + 8, ly + 25, OX + 20, ly + 25, C['ink'], 1.1, dash='dash', name='Legend true line'))
    O.append(text(OX + 23, ly + 20, 70, 10, [para([run('true value', 7)], 'left')], name='Legend true'))
    S.append(group(O, OX, OY, OW, OH, 'Output panel'))
    S.append(text(OX, OY + OH + 2, OW, 11, [para([run('updated every second', 7.5, italic=True, color=C['grey'])])],
                  name='Output note'))

    # ------------------------------------------------------------------ evaluation strip
    EY, EH = 210, 44
    E = [shape(0, EY, W, EH, 'roundRect', fill=None, line=C['ink'], lw=0.75, adj={'adj': 14000}, name='Evaluation strip')]
    for j in range(6):
        E += mini_person(14 + j * 11, EY + 8, C['ink'], f'Training person {j+1}', outline=True)
    E.append(shape(6, EY + 4, 72, 28, 'roundRect', line=C['ink'], lw=0.8, dash='dash', adj={'adj': 20000},
                   name='Training group outline'))
    E += mini_person(92, EY + 8, C['ink'], 'Test person')
    E.append(shape(84, EY + 4, 16, 28, 'roundRect', line=C['ink'], lw=0.8, dash='dash', adj={'adj': 30000},
                   name='Test person outline'))
    E.append(text(6, EY + 32, 72, 10, [para([run('train and calibrate', 7, color=C['grey'])])], name='Train label'))
    E.append(text(80, EY + 32, 24, 10, [para([run('test', 7, color=C['grey'])])], name='Test label'))
    E.append(text(112, EY + 5, W - 118, EH - 10,
                  [para([run('Leave-one-subject-out', 8, True)], 'left'),
                   para([run('Each person is predicted by methods trained and calibrated without them.', 8)], 'left')],
                  name='Evaluation text'))
    S.append(group(E, 0, EY, W, EH, 'Evaluation strip group'))

    # ------------------------------------------------------------------ document
    NS = ('xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas" '
          'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
          'xmlns:o="urn:schemas-microsoft-com:office:office" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
          'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
          'xmlns:v="urn:schemas-microsoft-com:vml" '
          'xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing" '
          'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
          'xmlns:w10="urn:schemas-microsoft-com:office:word" '
          'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
          'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
          'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup" '
          'xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk" '
          'xmlns:wne="http://schemas.microsoft.com/office/word/2006/wordml" '
          'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
          'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
          'mc:Ignorable="w14 wp14"')

    wgp = (f'<wpg:wgp><wpg:cNvGrpSpPr/><wpg:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{W*EMU}" cy="{H*EMU}"/>'
           f'<a:chOff x="0" y="0"/><a:chExt cx="{W*EMU}" cy="{H*EMU}"/></a:xfrm></wpg:grpSpPr>{"".join(S)}</wpg:wgp>')
    drawing = (f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
               f'<wp:extent cx="{W*EMU}" cy="{H*EMU}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
               f'<wp:docPr id="1" name="Figure 1"/><wp:cNvGraphicFramePr/>'
               f'<a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup">'
               f'{wgp}</a:graphicData></a:graphic></wp:inline></w:drawing>')
    fig_p = (f'<w:p><w:pPr><w:spacing w:before="0" w:after="120"/><w:jc w:val="center"/></w:pPr>'
             f'<w:r><mc:AlternateContent><mc:Choice Requires="wpg">{drawing}</mc:Choice></mc:AlternateContent></w:r></w:p>')

    def body_run(t, bold=False):
        rpr = f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:cs="{FONT}"/>' + ('<w:b/>' if bold else '') + \
              '<w:sz w:val="22"/><w:szCs w:val="22"/>'
        return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(t)}</w:t></w:r>'

    caption = ('<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="276" w:lineRule="auto"/><w:jc w:val="left"/></w:pPr>'
               + body_run('Figure 1. ', True)
               + body_run('Study design.') + '</w:p>')

    doc = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>{fig_p}{caption}'
           f'<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
           f'w:left="1440" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr></w:body></w:document>')

    styles = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              f'<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
              f'<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="{FONT}" w:eastAsia="{FONT}" w:hAnsi="{FONT}" '
              f'w:cs="{FONT}"/><w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault>'
              f'<w:pPrDefault><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:pPrDefault>'
              f'</w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/>'
              f'</w:style></w:styles>')
    ctypes = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
              '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
              '<Default Extension="xml" ContentType="application/xml"/>'
              '<Override PartName="/word/document.xml" '
              'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
              '<Override PartName="/word/styles.xml" '
              'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'officeDocument" Target="word/document.xml"/></Relationships>')
    docrels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
               'styles" Target="styles.xml"/></Relationships>')

    with zipfile.ZipFile(out_path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', ctypes)
        z.writestr('_rels/.rels', rels)
        z.writestr('word/document.xml', doc)
        z.writestr('word/styles.xml', styles)
        z.writestr('word/_rels/document.xml.rels', docrels)
    return out_path


if __name__ == '__main__':
    print('wrote', build(sys.argv[1] if len(sys.argv) > 1 else 'fig1_design.docx'))
