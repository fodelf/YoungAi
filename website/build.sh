#!/bin/sh
# 把项目网站拼成可发布的目录 website/_site (GitHub Pages 发的就是它; 本机预览也用它)。
#   用法: sh website/build.sh            → website/_site/
#        sh website/build.sh /tmp/out    → 指定输出目录
#   预览: python3 -m http.server -d website/_site 8080   然后开 http://localhost:8080/
# 截图和 logo 不在 website/ 里另存一份: 它们的正本在 docs/img/ 和 client/web/, README 也引用同一批文件,
# 在这里拷贝而不是复制进仓库, 截图更新后网站自动跟上。缺了哪张就直接报错退出, 不发一个缺图的站。
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
out=${1:-"$here/_site"}

hash8() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -c1-8
  else
    shasum -a 256 "$1" | cut -c1-8
  fi
}

rm -rf "$out"
mkdir -p "$out/img"
cp "$here/index.html" "$here/guide.html" "$out/"
cp -R "$here/assets" "$out/assets"

# 给 CSS/JS 自动拼内容哈希 (?v=xxxxxxxx)，避免 GitHub Pages max-age=600 导致新版 HTML 配到旧缓存 CSS/JS
css_v=$(hash8 "$out/assets/style.css")
js_v=$(hash8 "$out/assets/site.js")
for page in "$out/index.html" "$out/guide.html"; do
  sed -e "s|assets/style\.css|assets/style.css?v=$css_v|g" \
      -e "s|assets/site\.js|assets/site.js?v=$js_v|g" \
      "$page" > "$page.tmp"
  mv "$page.tmp" "$page"
done

for f in studio-workbench.png studio-workbench-en.png pelican-local-1214.png arch.png arch-en.png; do
  cp "$root/docs/img/$f" "$out/img/$f"
done
cp "$root/client/web/logo.jpg" "$out/img/logo.jpg"

# GitHub Pages 默认过 Jekyll, 会吞掉下划线开头的文件; 我们是纯静态页, 关掉它
touch "$out/.nojekyll"
echo "website built: $out (css=$css_v js=$js_v)"
