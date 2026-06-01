# 长沙二手房数据分析与智能推荐系统

基于 Selenium 的 58 同城长沙二手房爬虫 + 数据分析可视化 + 智能推荐系统。

## 📌 项目简介

本项目实现了一套完整的**数据采集 → 清洗分析 → 可视化 → 智能推荐**流程：
- 爬取 58 同城长沙 10 个行政区二手房信息
- 进行特征工程与数据清洗
- 生成 8 类可视化图表（含交互式房价热力图）
- 构建多条件智能推荐引擎

## 🛠 技术栈

| 模块 | 技术 |
|------|------|
| 爬虫 | Python、Selenium、ChromeDriver |
| 数据处理 | Pandas、NumPy、SciPy |
| 可视化 | Matplotlib、Seaborn、Folium |
| 地理编码 | 高德地图 API |
| 推荐系统 | 基于规则的排序引擎 |


## 🚀 快速开始

### 安装依赖

```bash
pip install selenium pandas numpy matplotlib seaborn folium scipy openpyxl requests
# 基础运行（每个区爬5页）
python spider.py

# 自定义参数
python spider.py --pages 10 --headless --resume
#数据分析
python analysis.py --csv cs58_ershoufang.csv
输出图表位于 figures/ 目录，包含：
城区单价箱线图
面积-单价散点回归
户型价格热力图
地铁溢价分析
年代气泡图
学区房密度图
交互式房价热力图（用浏览器打开 .html）
性价比指数 CPI 分布图

#智能推荐
python recommend.py
进入交互式界面，按提示选择：
区域、户型、楼层
地铁/医院/学区偏好
总价/单价范围
排序方式（性价比优先、价格优先等）
📊 核心特性
###断点续爬
爬虫支持中断后从上次位置继续，避免重复爬取。
###性价比指数 (CPI)
自定义指标：CPI = (室数 × 楼层权重) / 单价 × 10000，用于推荐排序。
###地理空间分析
通过高德地图 API 将房源地址转经纬度，生成交互式房价热力图。


⚙️ 环境要求
Python 3.8+
Chrome 浏览器
ChromeDriver（与 Chrome 版本匹配，或让 webdriver-manager 自动管理）

⚠️ 注意事项
请尊重 58 同城 robots.txt，本项目仅用于学习研究
高德地图 API Key 需自行申请替换（analysis.py 中的 AMAP_KEY）
爬虫速度不宜过快，代码已内置随机延迟
