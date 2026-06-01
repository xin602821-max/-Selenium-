import os
import re
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from scipy import stats
import folium
from folium.plugins import HeatMap
import requests
import time


# ============================================================
# 全局样式
# ============================================================
mpl.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Noto Sans CJK SC',
                                   'WenQuanYi Zen Hei', 'SimHei', 'Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['figure.dpi'] = 110
mpl.rcParams['savefig.dpi'] = 160
mpl.rcParams['savefig.bbox'] = 'tight'

PALETTE = {
    '岳麓': '#D7263D',
    '雨花': '#F46036',
    '芙蓉': '#2E86AB',
    '星沙': '#5C946E',
    '天心': '#E76F51',
    '开福': '#2A9D8F',
    '望城': '#A8E6CF',
    '宁乡': '#FFD93D',
    '浏阳': '#FF8B94',
    '长沙县': '#C7CEEA',
}
DISTRICT_ORDER = ['岳麓', '雨花', '天心', '开福', '芙蓉', '星沙', '望城', '宁乡', '浏阳', '长沙县']
ACCENT = '#1B1B1E'
GRID = '#E5E5E8'
BG = '#FAF9F6'

# 高德地图API配置
AMAP_KEY = "换成你自己的apikey"


def style_axes(ax, xlabel=None, ylabel=None):
    """统一图轴样式"""
    ax.set_facecolor(BG)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color('#888')
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors='#444', labelsize=10)
    ax.grid(axis='y', color=GRID, linewidth=0.7, zorder=0)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11, color='#333')
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11, color='#333')


def add_title(fig, title, subtitle=None):
    """统一在 figure 顶部加标题+副标题,避免与 axes 内容重叠"""
    fig.suptitle(title, fontsize=15, fontweight='bold', color=ACCENT,
                 x=0.06, y=0.97, ha='left')
    if subtitle:
        fig.text(0.06, 0.925, subtitle, fontsize=10, color='#666',
                 style='italic', ha='left')


# ============================================================
# 高德地图地理编码
# ============================================================
def geocode_address(address, city="长沙", key=AMAP_KEY):
    """
    使用高德地图API将地址转换为经纬度
    
    Args:
        address: 地址字符串
        city: 城市名称
        key: 高德地图API Key
    
    Returns:
        tuple: (longitude, latitude) 或 None
    """
    if not address or pd.isna(address):
        return None
    
    try:
        url = "https://restapi.amap.com/v3/geocode/geo"
        params = {
            'address': address,
            'city': city,
            'key': key,
            'output': 'json'
        }
        
        response = requests.get(url, params=params, timeout=5)
        data = response.json()
        
        if data['status'] == '1' and data['count'] != '0':
            location = data['geocodes'][0]['location']
            lon, lat = location.split(',')
            return (float(lon), float(lat))
        else:
            return None
    except Exception as e:
        print(f"地理编码失败: {address}, 错误: {e}")
        return None


def batch_geocode(df, address_col='community', delay=0.1):
    """
    批量地理编码，带延迟避免API限流
    
    Args:
        df: 数据框
        address_col: 地址列名
        delay: 每次请求间隔（秒）
    
    Returns:
        DataFrame: 添加了lon和lat列的数据框
    """
    print("\n开始地理编码（可能需要几分钟）...")
    
    # 检查是否已有经纬度数据
    if 'lon' in df.columns and 'lat' in df.columns:
        print("发现已有经纬度数据，跳过地理编码")
        return df
    
    coordinates = []
    total = len(df)
    
    for idx, row in df.iterrows():
        address = row.get(address_col, '')
        if pd.isna(address) or address == '':
            coordinates.append((np.nan, np.nan))
            continue
        
        # 尝试用小区名 + 区组合地址
        district = row.get('district', '')
        full_address = f"{district}{address}" if district and not pd.isna(district) else address
        
        coord = geocode_address(full_address)
        if coord:
            coordinates.append(coord)
        else:
            coordinates.append((np.nan, np.nan))
        
        # 显示进度
        if (idx + 1) % 50 == 0:
            success_count = sum(1 for c in coordinates if not np.isnan(c[0]))
            print(f"  进度: {idx+1}/{total}, 成功: {success_count}")
        
        # 延迟避免限流
        time.sleep(delay)
    
    df['lon'] = [c[0] for c in coordinates]
    df['lat'] = [c[1] for c in coordinates]
    
    success_count = df['lon'].notna().sum()
    print(f"✓ 地理编码完成: {success_count}/{total} 条成功")
    
    return df

# ============================================================
# 数据预处理
# ============================================================
def load_and_clean(csv_path):
    df = pd.read_csv(csv_path, encoding='utf-8-sig')

    # 1. 基础清洗
    def floor_level(s):
        if pd.isna(s): return np.nan
        for k in ['低层', '中层', '高层']:
            if k in s: return k
        return np.nan

    def floor_total(s):
        if pd.isna(s): return np.nan
        m = re.search(r'共(\d+)层', s)
        return int(m.group(1)) if m else np.nan

    df['floor_level'] = df['floor'].apply(floor_level)
    df['floor_total'] = df['floor'].apply(floor_total)

    def year_of(s):
        if pd.isna(s): return np.nan
        m = re.search(r'(\d{4})', str(s))
        return int(m.group(1)) if m else np.nan
    df['year'] = df['build_year'].apply(year_of)
    df['age'] = 2025 - df['year']

    df['rooms'] = df['layout'].str.extract(r'(\d+)室').astype(float)
    df['layout_simple'] = df['rooms'].apply(
        lambda x: f'{int(x)}室' if pd.notna(x) and x <= 4 else '5室及以上' if pd.notna(x) else np.nan
    )

    # 标签与装修判定
    df['tags'] = df['tags'].fillna('')
    df['has_metro'] = df['tags'].str.contains('近地铁')
    df['is_school'] = df['title'].str.contains(re.compile(r'学区|学位|名校|附中|附小|长郡|雅礼'), na=False)
    
    # 装修档次综合判定
    df['is_rough'] = df['title'].str.contains('毛坯', na=False)
    def deco(row):
        if row['is_rough']: return '毛坯'
        t = str(row['title'])
        if '豪装' in t or '豪华装修' in t: return '豪装'
        if '精装' in t: return '精装'
        if '简装' in t: return '简装/普装'
        return '未注明'
    df['decoration_grade'] = df.apply(deco, axis=1)

    # 2.构建刚需性价比指数 (CPI)
    def calculate_cpi(row):
        if pd.isna(row['unit_price']) or row['unit_price'] <= 0 or pd.isna(row['rooms']):
            return np.nan
        floor_weight = 1.1 if row['floor_level'] in ['中层', '高层'] else 0.9 if row['floor_level'] == '低层' else 1.0
        return (row['rooms'] * floor_weight) / row['unit_price'] * 10000

    df['cpi_index'] = df.apply(calculate_cpi, axis=1)

    df['district'] = pd.Categorical(df['district'], categories=DISTRICT_ORDER, ordered=True)
    return df

# ============================================================
# 图 1:城区单价箱线 + 均值散点
# ============================================================
def plot_district_box(df, out):
    fig, ax = plt.subplots(figsize=(11, 6.5))
    style_axes(ax, xlabel='', ylabel='单价(元/㎡)')

    data = [df[df['district'] == d]['unit_price'].dropna().values for d in DISTRICT_ORDER]
    colors = [PALETTE[d] for d in DISTRICT_ORDER]

    bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                    medianprops=dict(color='white', linewidth=2),
                    whiskerprops=dict(color='#666', linewidth=1),
                    capprops=dict(color='#666', linewidth=1),
                    flierprops=dict(marker='o', markersize=3.5, alpha=0.35,
                                    markerfacecolor='#999', markeredgecolor='none'))
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.78)
        patch.set_edgecolor(c)

    # 均值菱形
    means = [np.mean(d) for d in data]
    ax.scatter(range(1, len(DISTRICT_ORDER) + 1), means,
               marker='D', s=85, color=ACCENT, zorder=5,
               edgecolor='white', linewidth=1.5, label='均值')

    # 均值文字标注
    for i, m in enumerate(means, 1):
        ax.annotate(f'{m:.0f}', (i, m), xytext=(12, 0),
                    textcoords='offset points', va='center',
                    fontsize=10, fontweight='bold', color=ACCENT)

    ax.set_xticks(range(1, len(DISTRICT_ORDER) + 1))
    ax.set_xticklabels(DISTRICT_ORDER, fontsize=12)
    ax.legend(loc='upper right', frameon=False, fontsize=10)

    plt.subplots_adjust(top=0.86, left=0.08, right=0.96, bottom=0.08)
    plt.savefig(out, facecolor='white')
    plt.close()


# ============================================================
# 图 2:面积 vs 单价 散点 + 回归 + 边缘分布
# ============================================================
def plot_area_price_scatter(df, out):
    g = sns.JointGrid(data=df, x='area', y='unit_price', height=7, ratio=5, space=0.1)

    # 主体散点 — 按城区上色
    for d in DISTRICT_ORDER:
        sub = df[df['district'] == d]
        g.ax_joint.scatter(sub['area'], sub['unit_price'],
                           color=PALETTE[d], alpha=0.45, s=22,
                           edgecolor='white', linewidth=0.3, label=d)

    # 回归拟合(对全体)
    valid = df[['area', 'unit_price']].dropna()
    slope, intercept, r, p, _ = stats.linregress(valid['area'], valid['unit_price'])
    x_line = np.linspace(valid['area'].min(), valid['area'].max(), 100)
    g.ax_joint.plot(x_line, slope * x_line + intercept,
                    color=ACCENT, linewidth=2, linestyle='--',
                    label=f'回归 (r={r:.3f}, p<0.001)' if p < 0.001 else f'回归 (r={r:.3f})')

    # 边缘 KDE
    sns.kdeplot(data=valid, x='area', ax=g.ax_marg_x, color=ACCENT, fill=True, alpha=0.25, linewidth=1.2)
    sns.kdeplot(data=valid, y='unit_price', ax=g.ax_marg_y, color=ACCENT, fill=True, alpha=0.25, linewidth=1.2)

    style_axes(g.ax_joint,
               xlabel='建筑面积(㎡)', ylabel='单价(元/㎡)')
    g.figure.subplots_adjust(top=0.90, left=0.10, right=0.95)
    g.ax_joint.legend(loc='upper right', frameon=False, fontsize=9, ncol=2)
    g.ax_marg_x.set_facecolor(BG)
    g.ax_marg_y.set_facecolor(BG)
    for ax in [g.ax_marg_x, g.ax_marg_y]:
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    # 相关性结论
    g.ax_joint.text(0.02, 0.97,
                    f'Pearson r = {r:.3f}\n相关性: {"弱" if abs(r)<0.3 else "中等" if abs(r)<0.6 else "强"}',
                    transform=g.ax_joint.transAxes, va='top', fontsize=10,
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                              edgecolor='#ddd', alpha=0.9))

    plt.savefig(out, facecolor='white')
    plt.close()
    return r, p, slope, intercept


# ============================================================
# 图 3:城区 × 户型 单价热力图
# ============================================================
def plot_heatmap(df, out):
    fig, ax = plt.subplots(figsize=(11, 6))

    # 筛掉样本太少的户型
    top_layouts = df['layout'].value_counts()
    keep = top_layouts[top_layouts >= 15].index
    sub = df[df['layout'].isin(keep)]

    pivot = sub.pivot_table(values='unit_price', index='district',
                            columns='layout', aggfunc='mean').reindex(DISTRICT_ORDER)
    # 按整体均价排序列
    pivot = pivot[pivot.mean().sort_values(ascending=False).index]

    sns.heatmap(pivot, annot=True, fmt='.0f',
                cmap='RdYlBu_r', cbar_kws={'label': '均价(元/㎡)', 'shrink': 0.85},
                linewidths=2, linecolor='white',
                annot_kws={'fontsize': 10, 'fontweight': 'bold'}, ax=ax)

    style_axes(ax, xlabel='户型', ylabel='城区')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=11)
    # 热力图不需要网格
    ax.grid(False)

    plt.subplots_adjust(top=0.86, left=0.08, right=0.99, bottom=0.10)
    plt.savefig(out, facecolor='white')
    plt.close()



# ============================================================
# 图 4:地铁加成 —— 分组柱状图 + 溢价折线
# ============================================================
def plot_metro_effect(df, out):
    fig, ax = plt.subplots(figsize=(11, 6.5))
    style_axes(ax, xlabel='', ylabel='平均单价(元/㎡)')

    grouped = df.groupby(['district', 'has_metro'], observed=True)['unit_price'].mean().unstack()
    grouped.columns = ['非近地铁', '近地铁'] if False in grouped.columns else ['近地铁']

    # 重新整理列名
    grouped = df.groupby(['district', 'has_metro'], observed=True)['unit_price'].mean().unstack()
    grouped.columns = ['非近地铁' if not c else '近地铁' for c in grouped.columns]
    grouped = grouped.reindex(DISTRICT_ORDER)

    x = np.arange(len(DISTRICT_ORDER))
    w = 0.36
    ax.bar(x - w/2, grouped['非近地铁'], w, color='#B8B8B8',
           label='非近地铁', edgecolor='white', linewidth=1.2, zorder=3)
    ax.bar(x + w/2, grouped['近地铁'], w, color='#D7263D',
           label='近地铁', edgecolor='white', linewidth=1.2, zorder=3)

    # 数值标注
    for i, (a, b) in enumerate(zip(grouped['非近地铁'], grouped['近地铁'])):
        ax.text(i - w/2, a + 200, f'{a:.0f}', ha='center', fontsize=9, color='#555')
        ax.text(i + w/2, b + 200, f'{b:.0f}', ha='center', fontsize=9,
                color='#D7263D', fontweight='bold')

    # 溢价百分比折线 - 双轴
    ax2 = ax.twinx()
    ax2.set_facecolor(BG)
    premium = (grouped['近地铁'] - grouped['非近地铁']) / grouped['非近地铁'] * 100
    ax2.plot(x, premium, marker='o', color=ACCENT, linewidth=2.2,
             markersize=9, markerfacecolor='white', markeredgewidth=2,
             label='地铁溢价率(右轴)', zorder=4)
    # 把溢价率标签统一放在点上方
    for i, p in enumerate(premium):
        sign = '+' if p >= 0 else ''
        ax2.text(i, p + 1.8, f'{sign}{p:.1f}%',
                 ha='center', fontsize=10,
                 color=ACCENT, fontweight='bold')
    ax2.set_ylabel('地铁溢价率(%)', fontsize=11, color=ACCENT)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_color('#888')
    ax2.tick_params(colors=ACCENT)

    ax.set_xticks(x)
    ax.set_xticklabels(DISTRICT_ORDER, fontsize=12)

    # 合并图例
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='lower right', frameon=False, fontsize=10,
              bbox_to_anchor=(0.98, 0.02))

    plt.subplots_adjust(top=0.86, left=0.08, right=0.92, bottom=0.08)
    plt.savefig(out, facecolor='white')
    plt.close()
    return premium


# ============================================================
# 图 5:年代-单价 气泡图(气泡=面积,颜色=城区)
# ============================================================
def plot_year_bubble(df, out):
    fig, ax = plt.subplots(figsize=(12, 7))
    style_axes(ax, xlabel='建造年代', ylabel='单价(元/㎡)')

    sub = df.dropna(subset=['year', 'unit_price', 'area']).copy()
    sub = sub[(sub['year'] >= 1995) & (sub['year'] <= 2025)]

    # 抽样,避免过密
    if len(sub) > 800:
        sub = sub.sample(800, random_state=42)

    for d in DISTRICT_ORDER:
        s = sub[sub['district'] == d]
        ax.scatter(s['year'] + np.random.uniform(-0.25, 0.25, len(s)),  # x 抖动
                   s['unit_price'],
                   s=s['area'] * 1.6,  # 气泡大小=面积
                   color=PALETTE[d], alpha=0.42,
                   edgecolor='white', linewidth=0.4, label=d)

    # 各年代均价趋势线
    year_mean = sub.groupby(sub['year'].astype(int))['unit_price'].mean()
    year_mean = year_mean[year_mean.index >= 2000]
    ax.plot(year_mean.index, year_mean.values, color=ACCENT,
            linewidth=2, linestyle='-', alpha=0.85, label='年度均价趋势', zorder=5)

    ax.legend(loc='upper left', frameon=False, fontsize=10, ncol=2,
              title='城区', title_fontsize=10)

    # 气泡大小图例
    for i, sz in enumerate([60, 120, 200]):
        ax.scatter([], [], s=sz * 1.6, color='#999', alpha=0.5,
                   label=f'{sz}㎡')
    handles, labels = ax.get_legend_handles_labels()
    size_legend = ax.legend(handles[-3:], labels[-3:], loc='lower right',
                            frameon=False, fontsize=9, title='气泡 ≈ 建筑面积',
                            title_fontsize=9, labelspacing=1.2)
    ax.add_artist(size_legend)
    # 还原主图例
    ax.legend(handles[:5], labels[:5], loc='upper left', frameon=False,
              fontsize=10, ncol=2, title='城区', title_fontsize=10)

    plt.subplots_adjust(top=0.86, left=0.07, right=0.97, bottom=0.08)
    plt.savefig(out, facecolor='white')
    plt.close()


# ============================================================
# 图 6:学区房 vs 非学区房 KDE 密度叠加
# ============================================================
def plot_school_kde(df, out):
    fig, ax = plt.subplots(figsize=(11, 6.5))
    style_axes(ax, xlabel='单价(元/㎡)', ylabel='概率密度')

    school = df[df['is_school']]['unit_price'].dropna()
    normal = df[~df['is_school']]['unit_price'].dropna()

    sns.kdeplot(normal, ax=ax, fill=True, color='#2E86AB',
                alpha=0.45, linewidth=2.2, label=f'普通房源  (n={len(normal)})')
    sns.kdeplot(school, ax=ax, fill=True, color='#D7263D',
                alpha=0.55, linewidth=2.2, label=f'名校相关房源  (n={len(school)})')

    # 均值竖线
    m_normal = normal.mean()
    m_school = school.mean()
    ax.axvline(m_normal, color='#2E86AB', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.axvline(m_school, color='#D7263D', linestyle='--', linewidth=1.5, alpha=0.8)
    ymax = ax.get_ylim()[1]
    ax.text(m_normal, ymax * 0.95, f'均值\n{m_normal:.0f}',
            ha='center', fontsize=9, color='#2E86AB', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#2E86AB'))
    ax.text(m_school, ymax * 0.78, f'均값\n{m_school:.0f}',
            ha='center', fontsize=9, color='#D7263D', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#D7263D'))

    # T 检验
    t, p = stats.ttest_ind(school, normal, equal_var=False)
    diff_pct = (m_school - m_normal) / m_normal * 100
    sig = 'p < 0.001 ***' if p < 0.001 else f'p = {p:.3f}'
    ax.text(0.98, 0.65,
            f'名校溢价: {diff_pct:+.1f}%\nWelch t = {t:.2f}\n{sig}',
            transform=ax.transAxes, ha='right', va='top', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.6', facecolor='white',
                      edgecolor='#ddd', alpha=0.95))

    ax.legend(loc='upper right', frameon=False, fontsize=11)

    plt.subplots_adjust(top=0.86, left=0.08, right=0.96, bottom=0.08)
    plt.savefig(out, facecolor='white')
    plt.close()
    return diff_pct, p


# ============================================================
# 图 7: 长沙房价地理空间分布热力图（交互式地图 + 空间分析）
# ============================================================
def plot_price_map(df, out_html):
    """
    生成交互式房价热力图（使用真实经纬度）
    
    Args:
        df: 包含 lon, lat, unit_price 等字段的数据框
        out_html: 输出 HTML 文件路径
    """
    print("\n正在生成房价地理分布热力图...")
    
    # 验证经纬度数据存在
    if 'lon' not in df.columns or 'lat' not in df.columns:
        print("错误: 数据框中缺少经纬度列(lon/lat)！")
        print("请确保CSV文件包含 lon 和 lat 字段")
        return
    
    valid_count = df['lon'].notna().sum()
    if valid_count == 0:
        print("错误: 未检测到有效经纬度数据！")
        return
    
    print(f"使用CSV中的真实经纬度数据: {valid_count} 条有效记录")
    
    # 2. 长沙市中心坐标
    CHANGSHA_CENTER = [28.2282, 112.9388]
    
    # 3. 创建基础地图
    m = folium.Map(
        location=CHANGSHA_CENTER,
        zoom_start=11,
        tiles='CartoDB positron',
        control_scale=True
    )
    
    # 4. 准备热力图数据
    heat_data = []
    marker_data = []
    
    valid_df = df[['lon', 'lat', 'unit_price', 'district', 'community']].dropna(subset=['lon', 'lat'])
    
    for _, row in valid_df.iterrows():
        price = row['unit_price']
        if pd.notna(price) and price > 0:
            heat_data.append([row['lat'], row['lon'], price])
            marker_data.append(row)
    
    print(f"有效房源数据: {len(heat_data)} 条")
    
    # 6. 添加热力图层
    if heat_data:
        HeatMap(
            heat_data,
            name='价格热力图',
            min_opacity=0.3,
            max_val=max(df['unit_price'].dropna()),
            radius=18,
            blur=12,
            gradient={
                0.0: '#41B3A3',   # 低价 - 青绿色
                0.3: '#5C946E',   # 中低价 - 绿色
                0.5: '#F4A261',   # 中价 - 橙色
                0.7: '#F46036',   # 高价 - 橙红色
                1.0: '#D7263D'    # 最高价 - 红色
            }
        ).add_to(m)
    
    # 7. 添加区域标记（使用区域内房源的真实平均坐标）
    district_stats = df.groupby('district', observed=True)['unit_price'].agg(['mean', 'count'])
    
    for district, stats in district_stats.iterrows():
        # 使用区域内房源的真实平均坐标
        district_df = df[(df['district'] == district) & (df['lon'].notna())][['lon', 'lat']]
        
        if len(district_df) == 0:
            continue
        
        lat = district_df['lat'].mean()
        lon = district_df['lon'].mean()
        
        avg_price = stats['mean']
        count = int(stats['count'])
        
        # 根据价格确定标记颜色和大小
        if avg_price > 12000:
            color = '#D7263D'
            radius = 12
        elif avg_price > 10000:
            color = '#F46036'
            radius = 10
        elif avg_price > 8000:
            color = '#F4A261'
            radius = 8
        else:
            color = '#5C946E'
            radius = 6
        
        # 添加圆形标记
        popup_html = f'''
        <div style="font-family:'Microsoft YaHei'; min-width:200px;">
            <b style="font-size:14px;">{district}区</b><br>
            <hr style="margin:5px 0;">
            均价: <span style="color:{color}; font-weight:bold; font-size:13px;">{avg_price:.0f}</span> 元/㎡<br>
            样本数: {count} 套<br>
            价格等级: {'🔴 高' if avg_price > 10000 else '🟡 中' if avg_price > 8000 else '🟢 低'}<br>
        </div>
        '''
        
        folium.CircleMarker(
            location=[lat, lon],
            radius=radius,
            popup=folium.Popup(popup_html, max_width=250),
            color=color,
            fill=True,
            fillColor=color,
            fillOpacity=0.6,
            weight=2,
            tooltip=f"{district}: {avg_price:.0f}元/㎡ ({count}套)"
        ).add_to(m)
    
    # 8. 添加图例
    legend_html = '''
    <div style="position: fixed; bottom: 30px; left: 30px; width: 180px; 
                background-color: white; border:2px solid #ddd; 
                border-radius: 8px; padding: 12px; z-index:9999;
                font-family:'Microsoft YaHei'; font-size:12px;">
        <b style="font-size:14px;">📊 价格图例</b><br><br>
        <i style="background:#D7263D; width:15px; height:15px; 
                  display:inline-block; border-radius:3px;"></i> 
        &nbsp; >12000 元/㎡<br>
        <i style="background:#F46036; width:15px; height:15px; 
                  display:inline-block; border-radius:3px;"></i> 
        &nbsp; 10000-12000<br>
        <i style="background:#F4A261; width:15px; height:15px; 
                  display:inline-block; border-radius:3px;"></i> 
        &nbsp; 8000-10000<br>
        <i style="background:#5C946E; width:15px; height:15px; 
                  display:inline-block; border-radius:3px;"></i> 
        &nbsp; <8000 元/㎡<br>
        <hr style="margin:8px 0;">
        <small>💡 提示: 地图放大/缩小<br>&nbsp;&nbsp;&nbsp;&nbsp;点击圆形标记查看详细信息</small>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    

    folium.LayerControl(position='topright').add_to(m)

    # 9. 保存地图
    m.save(out_html)
    print(f"✓ 图07 房价热力图已保存至 {out_html}")
    print(f"  → 用浏览器打开查看交互式地图")
    print(f"  → 基于 {len(heat_data)} 个真实地理位置点")


# ============================================================
# 图 8: 各城区刚需 CPI 阶梯条形图
# ============================================================
def plot_cpi_distribution(df, out):
    """
    各城区刚需【性价比指数 CPI】跨区横向度量
    """
    fig, ax = plt.subplots(figsize=(11.5, 7.5))

    # 1. 计算核心统计量
    cpi_stats = df.groupby('district', observed=True)['cpi_index'].mean().reset_index()
    cpi_stats = cpi_stats.sort_values('cpi_index', ascending=False)
    global_mean = df['cpi_index'].mean()  # 全市均值线

    # 2. 设置坐标轴样式
    style_axes(ax, xlabel='性价比指数 (CPI)', ylabel='')

    # 3. 映射富有故事性的学术色彩矩阵
    colors = [PALETTE[d] for d in cpi_stats['district']]

    # 4. 绘制水平条形图
    bars = ax.barh(cpi_stats['district'], cpi_stats['cpi_index'],
                   color=colors, edgecolor='none', height=0.55, zorder=3)

    # 5. 精细微调网格线与边界
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=GRID, linewidth=0.7, linestyle=':', zorder=0)

    # 6. 绘制全市平均基准线
    ax.axvline(global_mean, color='#444444', linestyle='--', linewidth=1.5, zorder=4,
               label=f'全市均值基准线 ({global_mean:.2f})')

    # 7. 动态渲染高/低性价比背景双色仓
    xmin, xmax = 0, ax.get_xlim()[1] if ax.get_xlim()[1] > 8.5 else 9.0
    ax.set_xlim(xmin, xmax * 1.1)
    ax.axvspan(xmin, global_mean, color='#F8E9E9', alpha=0.4, zorder=1)
    ax.axvspan(global_mean, xmax * 1.1, color='#E9F5ED', alpha=0.4, zorder=1)

    # 8. 右侧定量数值精准标注
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.08, bar.get_y() + bar.get_height() / 2, f'{width:.2f}',
                va='center', ha='left', fontsize=10.5, fontweight='bold', color=ACCENT)

    # 9. 科学重新编排图例（Legend）布局，仅展示基准线
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='lower right', frameon=True, facecolor='#FFFFFF',
              edgecolor='#EEEEEE', fontsize=9.5, bbox_to_anchor=(0.98, 0.04), ncol=1)

    # 10. 核心防御：强制通过边界阻尼调整，杜绝任何学术切边
    plt.subplots_adjust(top=0.85, left=0.12, right=0.94, bottom=0.12)
    plt.savefig(out, facecolor='white', dpi=160)
    plt.close()
    print(f"✓ 图8 CPI分布图已保存至 {out}")


# ============================================================
# 文字结论
# ============================================================
def print_summary(df, area_r, metro_premium, school_diff_pct, school_p):
    print('\n' + '=' * 60)
    print('  长沙二手房数据分析结论')
    print('=' * 60)

    print(f"\n样本: {len(df)} 套有效房源 / {df['district'].nunique()} 个行政区")

    print("\n【1】城区均价对比")
    dist_stats = df.groupby('district', observed=True)['unit_price'].agg(['mean', 'median', 'count'])
    for d, row in dist_stats.iterrows():
        print(f"  {d}: 均价 {row['mean']:.0f} 元/㎡  中位 {row['median']:.0f}  样本 {int(row['count'])}")

    print(f"\n【2】面积-单价相关性: Pearson r = {area_r:.3f}")
    print(f"  → {'弱负相关:面积越大单价略低' if area_r < -0.1 else '弱相关' if abs(area_r) < 0.3 else '中等相关'}")

    print("\n【3】户型价格(单价均值)")
    lay = df.groupby('layout_simple', observed=True)['unit_price'].mean().sort_values(ascending=False)
    for k, v in lay.items():
        if pd.notna(k):
            print(f"  {k}: {v:.0f} 元/㎡")

    print("\n【4】装修档次价格")
    deco = df.groupby('decoration_grade', observed=True)['unit_price'].agg(['mean', 'count'])
    for k, row in deco.sort_values('mean', ascending=False).iterrows():
        print(f"  {k}: 均价 {row['mean']:.0f}  样本 {int(row['count'])}")

    print("\n【5】地铁配套溢价(各区)")
    for d, p in metro_premium.items():
        print(f"  {d}: {'+' if p >= 0 else ''}{p:.1f}%")

    print(f"\n【6】学区(名校相关)溢价: {school_diff_pct:+.1f}%  (p={school_p:.4f})")
    print(f"  → {'统计显著' if school_p < 0.05 else '不显著'}")

    print('=' * 60 + '\n')


# ============================================================
# 主流程
# ============================================================
def main(csv_path='cs58_ershoufang.csv', out_dir='figures', use_geocode=False, amap_key=None):
    os.makedirs(out_dir, exist_ok=True)
    
    # 优先加载带经纬度的数据（如果存在且未启用地理编码）
    if not use_geocode and os.path.exists('cs58_ershoufang_with_coords.csv'):
        print("发现已地理编码的数据文件，直接加载...")
        df = pd.read_csv('cs58_ershoufang_with_coords.csv', encoding='utf-8-sig')
        df['district'] = pd.Categorical(df['district'], categories=DISTRICT_ORDER, ordered=True)
    else:
        df = load_and_clean(csv_path)
        print(f"已加载 {len(df)} 条记录")
        
        # 可选：地理编码
        if use_geocode and amap_key:
            global AMAP_KEY
            AMAP_KEY = amap_key
            df = batch_geocode(df, address_col='community', delay=0.1)
            # 保存带经纬度的数据
            df.to_csv('cs58_ershoufang_with_coords.csv', index=False, encoding='utf-8-sig')
            print("✓ 已保存带经纬度的数据到 cs58_ershoufang_with_coords.csv")

    # 图1: 城区箱线图
    plot_district_box(df, f'{out_dir}/01_district_boxplot.png')
    print("✓ 图1 城区箱线图")

    # 图2: 面积-单价散点
    r, p, *_ = plot_area_price_scatter(df, f'{out_dir}/02_area_price_scatter.png')
    print("✓ 图2 面积-单价散点")

    # 图3: 城区户型热力图
    plot_heatmap(df, f'{out_dir}/03_district_layout_heatmap.png')
    print("✓ 图3 城区户型热力图")

    # 图4: 地铁影响
    metro_premium = plot_metro_effect(df, f'{out_dir}/04_metro_effect.png')
    print("✓ 图4 地铁影响")

    # 图5: 年代气泡图
    plot_year_bubble(df, f'{out_dir}/05_year_bubble.png')
    print("✓ 图5 年代气泡图")

    # 图6: 学区密度图
    school_diff, school_p = plot_school_kde(df, f'{out_dir}/06_school_kde.png')
    print("✓ 图6 学区密度图")

    # 图7: 房价地理热力图
    plot_price_map(df, f'{out_dir}/07_price_map.html')

    # 图8: CPI分布图
    plot_cpi_distribution(df, f'{out_dir}/08_cpi_distribution.png')
    print("✓ 图8 刚需CPI分布图")

    print_summary(df, r, metro_premium, school_diff, school_p)


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='cs58_ershoufang.csv', help='输入 csv')
    ap.add_argument('--out', default='figures', help='输出图片目录')
    ap.add_argument('--geocode', action='store_true', help='启用高德地图地理编码')
    ap.add_argument('--amap-key', default=None, help='高德地图API Key')
    args = ap.parse_args()
    main(args.csv, args.out, use_geocode=args.geocode, amap_key=args.amap_key)