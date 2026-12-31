"""Render the IMS timeline and statistics from this run's record-level warnings."""
import csv
import math
import argparse
from datetime import datetime
from itertools import groupby
from pathlib import Path


METHODS = {
    'Neural autoencoder': 'AE', 'PCA + Mahalanobis distance': 'PCA+MD',
    'Fuzzy C-means': 'FCM', 'One-class SVM': 'OCSVM', 'Isolation Forest': 'IF',
    'kNN distance': 'kNN', 'K-means distance': 'K-means',
    'Local Outlier Factor': 'LOF', 'B1-G': 'SNP-MCDS',
}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def plot_rows(folder):
    records = read(folder / 'IMS2_F1_records.csv')
    if [int(row['position']) for row in records] != list(range(149, 985)):
        raise ValueError('Missing, duplicate or out-of-order IMS records.')
    stamps = {int(row['position']): row['source'] for row in records}
    def time_label(pos):
        return datetime.strptime(stamps[pos], '%Y.%m.%d.%H.%M.%S').strftime('%d   %H:%M') if pos else '—'

    summary = {row['method']: row for row in read(folder / 'ims.csv')}
    for method, label in METHODS.items():
        field = method + '_warning'
        if any(r[field] not in ('0', '1') for r in records):
            raise ValueError(f'{method}: invalid warning flag')
        warned = [int(r['position']) for r in records if r[field] == '1']
        periods = []
        for _, group in groupby(enumerate(warned), key=lambda pair: pair[1] - pair[0]):
            positions = [pos for _, pos in group]
            periods.append((positions[0], positions[-1]))
        first = warned[0] if warned else None
        start = periods[-1][0] if warned and warned[-1] == 984 else None
        continuity = len(warned) / (985 - first) if first else None
        middle = sum(297 <= pos <= 836 for pos in warned)
        # Independently check the record-based reconstruction against the experiment summary.
        row = summary[method]
        expected = dict(first=str(first or ''), sustained=str(start or ''), time=stamps.get(first, ''),
                        segments=str(len(periods)), warned=str(len(warned)), middle=str(middle),
                        periods='; '.join(f'{u}-{v}' for u, v in periods))
        if any(row[k] != value for k, value in expected.items()) or (
            not math.isclose(float(row['continuity']), continuity, abs_tol=1e-12)
            if first else bool(row['continuity'])
        ):
            raise ValueError(f'{method}: IMS2_F1_records.csv and ims.csv disagree; figure generation stopped.')
        percent = f'{100 * continuity:.2f}' if first else '—'
        yield periods, (label, first or '—', time_label(first), start or '—',
                        time_label(start), percent, len(periods), middle)


def svg(rows):
    # Manuscript layout; the three windows are specified by the IMS evaluation protocol.
    parts = ['<svg width="5280" height="1650" viewBox="0 0 1760 550" xmlns="http://www.w3.org/2000/svg">']
    def x(pos):
        return 174 + (pos - 149) * 704 / 836
    def rect(left, top, width, height, color):
        parts.append(f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="{color}"/>')
    def text(value, left, top, size=27, weight=400, anchor='middle'):
        parts.append(f'<text x="{left}" y="{top}" font-family="Arial, Liberation Sans, sans-serif" font-weight="{weight}" xml:space="preserve" '
                     f'text-anchor="{anchor}" font-size="{size}" fill="#121d25">{value}</text>')

    rect(0, 0, 1760, 550, 'white')
    for begin, end, name in [(149, 296, 'Normal ref.'), (297, 836, 'Intermediate monitoring interval'), (837, 984, 'Abnormal ref.')]:
        width = x(end + 1) - x(begin)
        rect(x(begin), 4, width, 480, '#fbfcfd' if begin == 297 else '#e7edf1')
        text(name, x(begin) + width / 2, 36, 26 if begin == 297 else 19)
        text(f'{begin}–{end}', x(begin) + width / 2, 74, 25)
    text('Method', 78, 55)
    for left, title in [(890, 'First warning'), (1138, 'Sustained from')]:
        text(title, left + 120, 34)
        rect(left + 6, 46, 228, 1.5, '#778490')
        text('No.', left + 40, 76, 21)
        text('Day hh:mm', left + 159, 76, 21)
    for y, heading in zip((26, 50, 74), ('Cumulative', 'warning', 'continuity (%)')):
        text(heading, 1446, y, 20)
    text('Warning', 1559, 37, 20)
    text('episodes', 1559, 62, 20)
    for y, heading in zip((26, 50, 74), ('Warnings in', 'the intermediate', 'interval')):
        text(heading, 1684, y, 20)
    for y in (0, 86, 482):
        rect(0, y, 1760, 2 if y == 86 else 3, '#172a39')
    for pos in (297, 837):
        parts.append(f'<path d="M{x(pos)} 6v476" stroke="#60717d" stroke-width="2" stroke-dasharray="6,5"/>')
    for i, (periods, fields) in enumerate(rows):
        ours = fields[0] == 'SNP-MCDS'
        weight = 700 if ours else 400
        y = 109 + 44 * i
        if ours:
            rect(0, y - 22, 1760, 1.5, '#8896a0')
        text(fields[0], 0, y + 9, 25 if ours else 26, weight, 'start')
        rect(174, y, 704, 1.1, '#bdc6cc')
        for u, v in periods:
            rect(x(u), y - 11, x(v + 1) - x(u), 22, '#102a41' if ours else '#395771')
        for value, left in zip(fields[1:], (930, 1049, 1178, 1297, 1445, 1559, 1684), strict=True):
            text(value, left, y + 9, 27, weight)
    for pos in (149, 297, 425, 565, 705, 837, 984):
        rect(x(pos), 483, 1.75, 8, '#192630')
        text(pos, x(pos), 517, 24)
    text('Record number', 526, 546, 25)
    return ''.join(parts) + '</svg>'


def build(folder):
    data = svg(plot_rows(folder)).encode('utf-8')
    (folder / 'Figure11.svg').write_bytes(data)
    # The supplementary file index still cites this archival name for Fig. 11.
    (folder / 'Figure10.svg').write_bytes(data)
    print('Figure 11: verified all nine IMS timelines against 836 records and ims.csv.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='main directory containing the two IMS CSV files')
    build(parser.parse_args().folder)
