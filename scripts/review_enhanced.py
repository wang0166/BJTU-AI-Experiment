"""Build a local, filterable gallery from the recorded test predictions."""

from collections import Counter
from html import escape
from urllib.parse import quote

from evaluate_enhanced import DATA, OLD, ROOT, ZH, load_data, read_csv


def main():
    directory = ROOT / "experiments_enhanced/test"
    manifest, _, _ = load_data("test")
    rows = read_csv(directory / "predictions.csv")
    if [r["crop_path"] for r in rows] != [r["crop_path"] for r in manifest]:
        raise ValueError("Complete the full test evaluation first")
    old = {r["crop_path"]: int(r["predicted_id"]) for r in read_csv(OLD / "final_test/resnet18/predictions.csv")}
    counts = Counter()
    cards = []
    for r in sorted(rows, key=lambda r: -float(r["confidence"])):
        actual, pred = int(r["true_id"]), int(r["predicted_id"])
        if actual == pred:
            continue
        key = f"{actual}-{pred}"
        counts[key] += 1
        path = r["crop_path"]
        if not (DATA / path).is_file():
            raise FileNotFoundError(path)
        src = "../../processed/dataset-v1/" + quote(path)
        review = "已提示复核" if int(r["review"]) else "未提示复核"
        cards.append(f'''<article data-pair="{key}">
<a href="{src}"><img src="{src}" loading="lazy" alt="{escape(path)}"></a>
<h2>{ZH[actual]} → {ZH[pred]}</h2>
<p>增强版 {float(r["confidence"]):.1%} · {review}</p>
<p>原 ResNet18 预测为{ZH[old[path]]}</p><small>{escape(path)}</small></article>''')
    options = []
    for key, n in counts.most_common():
        a, b = map(int, key.split("-"))
        options.append(f'<option value="{key}">{ZH[a]} → {ZH[b]}（{n}）</option>')
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>木材缺陷识别 · 错分图集</title>
<style>
body{margin:32px auto;padding:0 4%;max-width:1200px;background:#f7f6f0;color:#263a33;font:16px/1.5 "Microsoft YaHei",sans-serif}
h1{font-size:30px}h2{font-size:18px;margin:8px 0}p{margin:4px 0}small{color:#56665e}
select{font:inherit;padding:8px;margin:14px 0;background:white;border:1px solid #79887c;border-radius:5px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(236px,1fr));gap:18px}
article{background:white;padding:14px;border-radius:9px;max-width:300px}img{display:block;width:100%;aspect-ratio:1}
</style><h1>增强版测试集错分图集</h1>
<p>箭头左侧是原始标注，右侧是增强版的第一名。按预测置信度从高到低排列，点击图片可查看原图。</p>
<label>筛选方向 <select id="filter"><option value="">全部错分（''' + str(len(cards)) + '''）</option>''' + "".join(options) + '''
</select></label><main>''' + "\n".join(cards) + '''</main>
<script>
const filter = document.querySelector('#filter');
filter.onchange = () => document.querySelectorAll('article').forEach(card => {
  card.hidden = Boolean(filter.value && card.dataset.pair !== filter.value);
});
</script></html>'''
    (directory / "errors.html").write_text(html, "utf-8")
    print(f"Gallery: {len(cards)} errors across {len(counts)} directions.")


if __name__ == "__main__":
    main()
