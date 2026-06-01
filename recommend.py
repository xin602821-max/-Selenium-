import os
import re
import warnings

warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np

# ============================================================
# 全局配置
# ============================================================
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


# ============================================================
# 数据预处理
# ============================================================
def load_and_clean(csv_path):
    """加载并预处理房源数据"""
    df = pd.read_csv(csv_path, encoding='utf-8-sig')

    # 楼层解析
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

    # 年代解析
    def year_of(s):
        if pd.isna(s): return np.nan
        m = re.search(r'(\d{4})', str(s))
        return int(m.group(1)) if m else np.nan

    df['year'] = df['build_year'].apply(year_of)
    df['age'] = 2025 - df['year']

    # 户型解析 - 支持室、厅、卫分别提取
    df['rooms'] = df['layout'].str.extract(r'(\d+)室').astype(float)
    df['halls'] = df['layout'].str.extract(r'(\d+)厅').astype(float)
    df['baths'] = df['layout'].str.extract(r'(\d+)卫').astype(float)

    df['layout_simple'] = df['rooms'].apply(
        lambda x: f'{int(x)}室' if pd.notna(x) and x <= 4 else '5室及以上' if pd.notna(x) else np.nan
    )

    # 标签处理
    df['tags'] = df['tags'].fillna('')
    df['has_metro'] = df['tags'].str.contains('近地铁')
    df['has_hospital'] = df['tags'].str.contains('近医院|医院') | df['title'].str.contains('近医院|医院', na=False)
    df['is_school'] = df['title'].str.contains(re.compile(r'学区|学位|名校|附中|附小|长郡|雅礼'), na=False)

    # 装修档次判定
    df['is_rough'] = df['title'].str.contains('毛坯', na=False)

    def deco(row):
        if row['is_rough']: return '毛坯'
        t = str(row['title'])
        if '豪装' in t or '豪华装修' in t: return '豪装'
        if '精装' in t: return '精装'
        if '简装' in t: return '简装/普装'
        return '未注明'

    df['decoration_grade'] = df.apply(deco, axis=1)

    # 计算性价比指数 (CPI)
    def calculate_cpi(row):
        if pd.isna(row['unit_price']) or row['unit_price'] <= 0 or pd.isna(row['rooms']):
            return np.nan
        floor_weight = 1.1 if row['floor_level'] in ['中层', '高层'] else 0.9 if row['floor_level'] == '低层' else 1.0
        return (row['rooms'] * floor_weight) / row['unit_price'] * 10000

    df['cpi_index'] = df.apply(calculate_cpi, axis=1)
    df['district'] = pd.Categorical(df['district'], categories=DISTRICT_ORDER, ordered=True)

    return df


# ============================================================
# 房屋推荐核心函数
# ============================================================
def recommend_houses(df,
                     districts=None,
                     rooms=None,
                     halls=None,
                     baths=None,
                     layouts=None,
                     decorations=None,
                     floor_levels=None,
                     has_metro=None,
                     has_hospital=None,
                     is_school=None,
                     min_price=None,
                     max_price=None,
                     min_unit_price=None,
                     max_unit_price=None,
                     sort_by='cpi',
                     top_n=10):
    """
    根据用户偏好推荐二手房源

    Args:
        df: 房源数据框
        districts: 区域列表，如 ['岳麓', '雨花']，None表示不限制
        rooms: 室数量列表，如 [2, 3]，None表示不限制
        halls: 厅数量列表，如 [1, 2]，None表示不限制
        baths: 卫数量列表，如 [1, 2]，None表示不限制
        layouts: 完整户型列表，如 ['3室2厅2卫']，None表示不限制
        decorations: 装修方式列表，如 ['精装', '豪装']，None表示不限制
        floor_levels: 楼层类型列表，如 ['中层', '高层']，None表示不限制
        has_metro: 是否近地铁，True/False/None
        has_hospital: 是否近医院，True/False/None
        is_school: 是否学区房，True/False/None
        min_price: 最低总价(万)
        max_price: 最高总价(万)
        min_unit_price: 最低单价(元/㎡)
        max_unit_price: 最高单价(元/㎡)
        sort_by: 排序方式: 'cpi'(性价比), 'unit_price'(单价), 'total_price'(总价),
                 'area'(面积), 'newest'(房龄), 'metro'(地铁), 'school'(学区)
        top_n: 返回推荐数量

    Returns:
        DataFrame: 推荐房源列表
    """
    result = df.copy()

    # 1. 区域筛选
    if districts and len(districts) > 0:
        result = result[result['district'].isin(districts)]

    # 2. 户型筛选 - 支持室、厅、卫分别筛选
    if rooms and len(rooms) > 0:
        result = result[result['rooms'].isin(rooms)]
    if halls and len(halls) > 0:
        result = result[result['halls'].isin(halls)]
    if baths and len(baths) > 0:
        result = result[result['baths'].isin(baths)]
    if layouts and len(layouts) > 0:
        result = result[result['layout'].str.contains('|'.join(layouts), na=False)]

    # 3. 楼层类型筛选
    if floor_levels and len(floor_levels) > 0:
        result = result[result['floor_level'].isin(floor_levels)]

    # 4. 配套设施筛选
    if has_metro is not None:
        result = result[result['has_metro'] == has_metro]
    if has_hospital is not None:
        result = result[result['has_hospital'] == has_hospital]
    if is_school is not None:
        result = result[result['is_school'] == is_school]

    # 5. 装修方式筛选
    if decorations and len(decorations) > 0:
        result = result[result['decoration_grade'].isin(decorations)]

    # 6. 价格筛选
    if min_price is not None:
        result = result[result['total_price'] >= min_price]
    if max_price is not None:
        result = result[result['total_price'] <= max_price]
    if min_unit_price is not None:
        result = result[result['unit_price'] >= min_unit_price]
    if max_unit_price is not None:
        result = result[result['unit_price'] <= max_unit_price]

    # 7. 过滤有效数据
    result = result.dropna(subset=['unit_price', 'total_price', 'area'])
    result = result[(result['unit_price'] > 0) & (result['total_price'] > 0) & (result['area'] > 0)]

    # 8. 排序
    sort_columns = {
        'cpi': ['cpi_index', 'unit_price'],
        'unit_price': ['unit_price'],
        'total_price': ['total_price'],
        'area': ['area'],
        'newest': ['year', 'unit_price'],
        'metro': ['has_metro', 'cpi_index'],
        'school': ['is_school', 'cpi_index'],
        'hospital': ['has_hospital', 'cpi_index']
    }

    ascending = {
        'cpi': [False, True],
        'unit_price': [True],
        'total_price': [True],
        'area': [False],
        'newest': [False, True],
        'metro': [False, False],
        'school': [False, False],
        'hospital': [False, False]
    }

    sort_cols = sort_columns.get(sort_by, ['cpi_index'])
    sort_asc = ascending.get(sort_by, [False])

    result = result.sort_values(sort_cols, ascending=sort_asc)

    return result.head(top_n)


# ============================================================
# 格式化输出
# ============================================================
def format_recommendation_output(recommendations):
    """格式化推荐结果输出"""
    if len(recommendations) == 0:
        print("\n未找到符合条件的房源")
        return

    print(f"\n推荐 {len(recommendations)} 套优质房源:")
    print("=" * 80)

    for idx, (_, row) in enumerate(recommendations.iterrows(), 1):
        tags = str(row.get('tags', '')).split('|') if row.get('tags') else []
        tag_display = ' '.join(tags[:4]) if tags else ''

        floor_info = f"{row['floor']}" if pd.notna(row['floor']) else ''
        deco_tag = row.get('decoration_grade', '')

        # 配套设施文本
        facilities = []
        if row.get('has_metro'):
            facilities.append('近地铁')
        if row.get('has_hospital'):
            facilities.append('近医院')
        if row.get('is_school'):
            facilities.append('学区房')
        facilities_str = ', '.join(facilities) if facilities else '无'

        print(f"\n【推荐 {idx}】")
        print(f"  小区: {row['community']}")
        print(f"  位置: {row['district']}区 {row['shangquan']}")
        print(f"  户型: {row['layout']} | 面积: {row['area']:.1f}㎡ | 楼层: {floor_info}")
        print(f"  总价: {row['total_price']:.1f}万 | 单价: {row['unit_price']:.0f}元/㎡")
        print(f"  建造年代: {row['build_year']} | 装修: {deco_tag}")
        print(f"  配套: {facilities_str} | 标签: {tag_display}")
        print(f"  标题: {row['title']}")
        if pd.notna(row.get('url')):
            print(f"  链接: {row['url']}")

        if pd.notna(row.get('cpi_index')):
            cpi_score = (row['cpi_index'] / 5) * 100
            print(f"  性价比指数: {row['cpi_index']:.2f} ({cpi_score:.0f}分)")

    print("\n" + "=" * 80)
    print("提示: 推荐结果按您选择的排序方式排列")


# ============================================================
# 交互式推荐界面
# ============================================================
def interactive_recommendation(df):
    """交互式推荐界面"""
    print("\n" + "=" * 60)
    print("    长沙二手房智能推荐系统")
    print("=" * 60)

    # 1. 区域选择
    print("\n【1/9】选择区域 (可多选，用空格分隔，回车跳过)")
    print(f"可选区域: {', '.join(DISTRICT_ORDER)}")
    district_input = input("请输入区域: ").strip()
    districts = [d.strip() for d in district_input.split()] if district_input else None

    # 2. 室数量选择
    print("\n【2/9】选择室数量 (可多选，用空格分隔，回车跳过)")
    print("可选: 1 2 3 4 5 及以上")
    rooms_input = input("请输入室数量: ").strip()
    rooms = []
    if rooms_input:
        for r in rooms_input.split():
            if r == '及以上' or r == '5及以上':
                rooms.extend([5.0, 6.0, 7.0, 8.0])
            else:
                try:
                    rooms.append(float(r))
                except ValueError:
                    pass
        rooms = list(set(rooms)) if rooms else None
    else:
        rooms = None

    # 3. 厅数量选择
    print("\n【3/9】选择厅数量 (可多选，用空格分隔，回车跳过)")
    print("可选: 1 2 3")
    halls_input = input("请输入厅数量: ").strip()
    halls = []
    if halls_input:
        for h in halls_input.split():
            try:
                halls.append(float(h))
            except ValueError:
                pass
        halls = list(set(halls)) if halls else None
    else:
        halls = None

    # 4. 卫数量选择
    print("\n【4/9】选择卫数量 (可多选，用空格分隔，回车跳过)")
    print("可选: 1 2 3 及以上")
    baths_input = input("请输入卫数量: ").strip()
    baths = []
    if baths_input:
        for b in baths_input.split():
            if b == '及以上' or b == '3及以上':
                baths.extend([3.0, 4.0, 5.0])
            else:
                try:
                    baths.append(float(b))
                except ValueError:
                    pass
        baths = list(set(baths)) if baths else None
    else:
        baths = None

    # 5. 楼层类型选择
    print("\n【5/9】选择楼层类型 (可多选，用空格分隔，回车跳过)")
    print("可选: 低层 中层 高层")
    floor_input = input("请输入楼层类型: ").strip()
    floor_levels = [f.strip() for f in floor_input.split()] if floor_input else None

    # 6. 配套设施筛选
    print("\n【6/9】配套设施筛选 (输入 y 选择，回车跳过)")
    metro_choice = input("是否需要近地铁? (y/n/回车): ").strip().lower()
    has_metro = True if metro_choice == 'y' else False if metro_choice == 'n' else None

    hospital_choice = input("是否需要近医院? (y/n/回车): ").strip().lower()
    has_hospital = True if hospital_choice == 'y' else False if hospital_choice == 'n' else None

    school_choice = input("是否需要学区房? (y/n/回车): ").strip().lower()
    is_school = True if school_choice == 'y' else False if school_choice == 'n' else None

    # 7. 装修方式选择
    print("\n【7/9】选择装修方式 (可多选，用空格分隔，回车跳过)")
    print("可选: 毛坯 简装/普装 精装 豪装 未注明")
    deco_input = input("请输入装修方式: ").strip()
    decorations = [d.strip() for d in deco_input.split()] if deco_input else None

    # 8. 总价范围
    print("\n【8/9】总价范围(万元) (回车跳过)")
    min_price_input = input("最低总价: ").strip()
    max_price_input = input("最高总价: ").strip()
    min_price = float(min_price_input) if min_price_input else None
    max_price = float(max_price_input) if max_price_input else None

    # 9. 排序方式
    print("\n【9/9】选择排序方式")
    print("  1. cpi - 性价比优先 (推荐)")
    print("  2. unit_price - 单价从低到高")
    print("  3. total_price - 总价从低到高")
    print("  4. area - 面积从大到小")
    print("  5. newest - 房龄最新优先")
    print("  6. metro - 近地铁优先")
    print("  7. school - 学区房优先")
    print("  8. hospital - 近医院优先")
    sort_choice = input("请输入编号(默认1): ").strip()
    sort_map = {'1': 'cpi', '2': 'unit_price', '3': 'total_price',
                '4': 'area', '5': 'newest', '6': 'metro', '7': 'school', '8': 'hospital'}
    sort_by = sort_map.get(sort_choice, 'cpi')

    # 执行推荐
    print("\n正在搜索符合条件的房源...")
    recommendations = recommend_houses(
        df,
        districts=districts,
        rooms=rooms,
        halls=halls,
        baths=baths,
        floor_levels=floor_levels,
        has_metro=has_metro,
        has_hospital=has_hospital,
        is_school=is_school,
        decorations=decorations,
        min_price=min_price,
        max_price=max_price,
        sort_by=sort_by,
        top_n=10
    )

    # 输出结果
    format_recommendation_output(recommendations)

    return recommendations


# ============================================================
# 主入口
# ============================================================
def main(csv_path='cs58_ershoufang.csv'):
    """主函数"""
    if not os.path.exists(csv_path):
        print(f"错误: 文件不存在 - {csv_path}")
        print("请确保CSV文件已生成，或使用 --csv 参数指定文件路径")
        return

    print(f"\n正在加载房源数据...")
    df = load_and_clean(csv_path)
    print(f"✓ 成功加载 {len(df)} 条房源数据")
    print(f"✓ 覆盖 {df['district'].nunique()} 个行政区")

    interactive_recommendation(df)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='长沙二手房智能推荐系统')
    parser.add_argument('--csv', default='cs58_ershoufang.csv', help='输入CSV文件路径')
    args = parser.parse_args()

    main(args.csv)


