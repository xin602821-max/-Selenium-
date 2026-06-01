import os
import re
import json
import time
import random
import logging
import argparse
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional
from functools import wraps
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import (
    TimeoutException, NoSuchElementException, WebDriverException,
    StaleElementReferenceException
)

import pandas as pd


# ============================================================
# 配置区
# ============================================================
BASE_URL = "https://cs.58.com"

DISTRICTS: Dict[str, str] = {
    "岳麓":   f"{BASE_URL}/yuelu/ershoufang/",
    "雨花":   f"{BASE_URL}/csyuhua/ershoufang/",
    "天心":   f"{BASE_URL}/tianxinqu/ershoufang/",
    "开福":   f"{BASE_URL}/kaifu/ershoufang/",
    "芙蓉":   f"{BASE_URL}/furong/ershoufang/",
    "星沙":   f"{BASE_URL}/xingsha/ershoufang/",
    "望城":   f"{BASE_URL}/cswc/ershoufang/",
    "宁乡":   f"{BASE_URL}/ningxiangcs/ershoufang/",
    "浏阳":   f"{BASE_URL}/liuyangcs/ershoufang/",
    "长沙县": f"{BASE_URL}/changshaxiancs/ershoufang/",
}

CURL_COOKIE = (
    "f=n; commontopbar_new_city_info=414%7C%E9%95%BF%E6%B2%99%7Ccs; "
    "commontopbar_ipcity=bj%7C%E5%8C%97%E4%BA%AC%7C0; 58home=bj; "
    "id58=CkwAImoJg5Z1GG11GXf+Ag==; city=bj; "
    "58tj_uuid=419163b3-c222-4a59-8de7-d45a480161b5; new_uv=1; als=0; "
    "aQQ_ajkguid=2A534EF8-2B31-43D8-B1A1-D66B639A480B; "
    "sessid=0689D2FD-7745-48D0-A157-2EC7D1E621C9; ctid=414"
)

CHECKPOINT_FILE = "checkpoint.json"
MAX_RETRIES = 3
RETRY_DELAY_BASE = 2


# ============================================================
# 重试装饰器
# ============================================================
def retry(max_attempts: int = MAX_RETRIES, 
          delay_base: float = RETRY_DELAY_BASE,
          exceptions: tuple = (TimeoutException, WebDriverException)):
    """
    重试装饰器：当捕获到指定异常时自动重试
    
    Args:
        max_attempts: 最大重试次数（包含首次尝试）
        delay_base: 基础延迟秒数，实际延迟会随机增加
        exceptions: 需要捕获并重试的异常类型元组
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_attempts:
                        delay = delay_base * attempt + random.uniform(0, 1)
                        logger_name = args[0].__class__.__name__ if args else "unknown"
                        logging.getLogger("cs58").warning(
                            f"[重试] {func.__name__} 第{attempt}次失败: {str(e)[:100]}, "
                            f"{delay:.1f}秒后重试({attempt}/{max_attempts})"
                        )
                        time.sleep(delay)
                    else:
                        logging.getLogger("cs58").error(
                            f"[失败] {func.__name__} 达到最大重试次数({max_attempts}), 放弃"
                        )
                except Exception as e:
                    logging.getLogger("cs58").error(
                        f"[异常] {func.__name__} 发生未预期异常: {e}"
                    )
                    raise
            raise last_exception
        return wrapper
    return decorator


# ============================================================
# 数据结构
# ============================================================
@dataclass
class House:
    district: str = ""          # 行政区(岳麓/雨花/...)
    page: int = 0               # 来自第几页
    title: str = ""             # 房源标题
    community: str = ""         # 小区名称
    shangquan: str = ""         # 商圈(细分位置)
    address: str = ""           # 地址
    layout: str = ""            # 户型(如 "3室2厅2卫")
    area: float = 0.0           # 建筑面积 ㎡
    orientation: str = ""       # 朝向(南/南北/...)
    floor: str = ""             # 楼层(如 "高层(共34层)")
    build_year: str = ""        # 建造年代(如 "2017年建造")
    total_price: float = 0.0    # 总价(万)
    unit_price: float = 0.0     # 单价(元/㎡)
    tags: List[str] = field(default_factory=list)  # 标签
    url: str = ""               # 详情页 URL


# ============================================================
# 断点管理
# ============================================================
class CheckpointManager:
    """管理断点续爬的状态"""
    
    def __init__(self, checkpoint_file: str = CHECKPOINT_FILE):
        self.checkpoint_file = checkpoint_file
        self.state = self._load_state()
    
    def _load_state(self) -> dict:
        """加载断点状态"""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                logging.getLogger("cs58").info(f"加载断点文件: {self.checkpoint_file}")
                return state
            except Exception as e:
                logging.getLogger("cs58").warning(f"断点文件加载失败: {e}, 将从头开始")
        return {
            "completed_districts": [],
            "current_district": None,
            "current_page": 0,
            "total_houses": 0,
            "houses_by_district": {}
        }
    
    def save_state(self):
        """保存当前状态到文件"""
        try:
            with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(self.state, f, ensure_ascii=False, indent=2)
            logging.getLogger("cs58").debug(f"断点已保存: {self.checkpoint_file}")
        except Exception as e:
            logging.getLogger("cs58").error(f"保存断点失败: {e}")
    
    def mark_district_complete(self, district: str, house_count: int):
        """标记某个区域已完成"""
        if district not in self.state["completed_districts"]:
            self.state["completed_districts"].append(district)
        self.state["houses_by_district"][district] = house_count
        self.state["total_houses"] = sum(self.state["houses_by_district"].values())
        self.save_state()
    
    def update_current_progress(self, district: str, page: int):
        """更新当前区域的进度"""
        self.state["current_district"] = district
        self.state["current_page"] = page
        self.save_state()
    
    def is_district_completed(self, district: str) -> bool:
        """检查某个区域是否已完成"""
        return district in self.state["completed_districts"]
    
    def get_remaining_districts(self, all_districts: list) -> list:
        """获取尚未完成的区域列表"""
        return [d for d in all_districts if not self.is_district_completed(d)]
    
    def clear(self):
        """清除断点文件（全新开始时调用）"""
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)
            logging.getLogger("cs58").info("断点文件已清除")


# ============================================================
# 日志
# ============================================================
def setup_logger(log_file: str = "crawler.log") -> logging.Logger:
    logger = logging.getLogger("cs58")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


# ============================================================
# 浏览器
# ============================================================
def build_driver(headless: bool = False,
                 chromedriver_path: Optional[str] = None) -> webdriver.Chrome:
    """构建一个尽量像真实用户的 Chrome 浏览器。"""
    opts = Options()
    if headless:
        # 新版 headless 反爬检测更少
        opts.add_argument("--headless=new")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--start-maximized")
    opts.add_argument("--lang=zh-CN")
    opts.add_argument(
        "user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/148.0.0.0 Safari/537.36"
    )
    # 隐藏 webdriver 特征
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)

    if chromedriver_path:
        service = Service(chromedriver_path)
        driver = webdriver.Chrome(service=service, options=opts)
    else:
        driver = webdriver.Chrome(options=opts)

    # 进一步抹掉 navigator.webdriver
    driver.execute_cdp_cmd(
        "Page.addScriptToEvaluateOnNewDocument",
        {"source":
         "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
         },
    )
    driver.set_page_load_timeout(30)
    return driver


def attach_cookies(driver: webdriver.Chrome, cookie_str: str, domain: str = ".58.com") -> None:
    """把 curl 里那一串 Cookie 注入到浏览器。需要先访问过同 domain 的页面。"""
    for kv in cookie_str.split(";"):
        kv = kv.strip()
        if not kv or "=" not in kv:
            continue
        name, value = kv.split("=", 1)
        try:
            driver.add_cookie({
                "name": name.strip(),
                "value": value.strip(),
                "domain": domain,
                "path": "/",
            })
        except Exception:
            # 个别 cookie 写入失败不影响主流程
            pass


# ============================================================
# 反爬辅助: 随机停留 + 模拟滚动
# ============================================================
def human_sleep(a: float = 1.2, b: float = 3.0) -> None:
    time.sleep(random.uniform(a, b))


def smooth_scroll_to_bottom(driver: webdriver.Chrome,
                            step: int = 600,
                            pause: float = 0.4) -> None:
    """缓慢滚动到页面底部,触发懒加载图片/卡片。"""
    last_h = driver.execute_script("return document.body.scrollHeight")
    pos = 0
    while pos < last_h:
        pos += step + random.randint(-80, 80)
        driver.execute_script(f"window.scrollTo(0, {pos});")
        time.sleep(pause + random.uniform(-0.15, 0.25))
        new_h = driver.execute_script("return document.body.scrollHeight")
        if new_h > last_h:           # 滚动过程中加载出了新内容
            last_h = new_h
    # 回到中部,避免某些站点检测"长时间停留在底"
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
    time.sleep(0.3)


# ============================================================
# 解析单张卡片
# ============================================================
# 这些选择器对应HTML 里 <div class="property"> 这一卡片结构
CARD_CSS = "section.list div.property"
# 推荐卡片(附近新楼盘) class 是 xfitem,不属于真实二手房列表,要排除
RECOMMEND_CSS = "div.xfitem"


def _safe_text(parent, css: str) -> str:
    try:
        return parent.find_element(By.CSS_SELECTOR, css).text.strip()
    except NoSuchElementException:
        return ""


def _safe_attr(parent, css: str, attr: str) -> str:
    try:
        return parent.find_element(By.CSS_SELECTOR, css).get_attribute(attr) or ""
    except NoSuchElementException:
        return ""


def parse_card(card, district: str, page: int, logger: logging.Logger) -> Optional[House]:
    """从一张房源卡片元素中解析字段。"""
    try:
        h = House(district=district, page=page)

        # 标题 + URL
        try:
            title_el = card.find_element(By.CSS_SELECTOR, "h3.property-content-title-name")
            h.title = title_el.get_attribute("title") or title_el.text.strip()
        except NoSuchElementException:
            pass

        h.url = _safe_attr(card, "a.property-ex", "href")

        # 户型 / 面积 / 朝向 / 楼层 / 建造年代
        info_texts: List[str] = []
        for p in card.find_elements(
            By.CSS_SELECTOR,
            "div.property-content-info:not(.property-content-info-comm) "
            "p.property-content-info-text",
        ):
            t = p.text.strip().replace("\n", "")
            if t:
                info_texts.append(t)

        # 第一个 p 是户型,它里面是几个 span 拼起来的: "3 室 2 厅 1 卫"
        # 我们把空格去掉,统一成 "3室2厅1卫"
        if info_texts:
            h.layout = re.sub(r"\s+", "", info_texts[0])
        # 后面几个依次是 面积/朝向/楼层/年代,但顺序在不同卡片可能略有差异,
        # 用正则识别更稳:
        for txt in info_texts[1:]:
            t = txt.strip()
            if not t:
                continue
            if "㎡" in t or re.search(r"\d+(\.\d+)?平", t):
                m = re.search(r"(\d+(?:\.\d+)?)", t)
                if m:
                    h.area = float(m.group(1))
            elif "年建造" in t or re.fullmatch(r"\d{4}", t):
                h.build_year = t
            elif ("层" in t) and ("共" in t or "层)" in t or "底层" in t
                                  or "低层" in t or "中层" in t
                                  or "高层" in t or "顶层" in t):
                h.floor = t
            elif t in ("东", "南", "西", "北", "南北", "东西",
                       "东南", "西南", "东北", "西北"):
                h.orientation = t

        # 小区 + 地址(商圈)
        h.community = _safe_text(card, "p.property-content-info-comm-name")
        addr_spans = card.find_elements(
            By.CSS_SELECTOR,
            "p.property-content-info-comm-address span",
        )
        addr_parts = [s.text.strip() for s in addr_spans if s.text.strip()]
        # 通常是 [区, 商圈, 详细地址]
        if len(addr_parts) >= 2:
            h.shangquan = addr_parts[1]
        if addr_parts:
            h.address = " ".join(addr_parts)

        # 标签(南北 / 满五年 / 近地铁 / 学区房 / 多人关注 / 经纪人力荐 ...)
        tag_els = card.find_elements(
            By.CSS_SELECTOR, "span.property-content-info-tag"
        )
        h.tags = [el.text.strip() for el in tag_els if el.text.strip()]

        # 总价 / 单价
        price_total_text = _safe_text(card, "p.property-price-total span.property-price-total-num")
        if price_total_text:
            try:
                h.total_price = float(price_total_text)
            except ValueError:
                pass
        unit_text = _safe_text(card, "p.property-price-average")
        m = re.search(r"(\d+(?:\.\d+)?)\s*元/㎡", unit_text)
        if m:
            h.unit_price = float(m.group(1))

        # 至少要有小区名或总价,否则视为脏卡片
        if not h.community and h.total_price == 0:
            return None
        return h
    except StaleElementReferenceException:
        logger.debug("StaleElement, skip card")
        return None
    except Exception as e:
        logger.warning(f"parse_card 解析失败: {e}")
        return None


# ============================================================
# 翻页 / 单区抓取
# ============================================================
def build_page_url(base: str, page: int) -> str:
    """58 同城列表第 1 页是 base,第 N(>1) 页是 base + 'pN/'"""
    base = base.rstrip("/") + "/"
    if page <= 1:
        return base
    return f"{base}p{page}/"


@retry(max_attempts=MAX_RETRIES, delay_base=RETRY_DELAY_BASE)
def crawl_one_page(driver: webdriver.Chrome,
                   url: str,
                   district: str,
                   page: int,
                   logger: logging.Logger) -> List[House]:
    """
    抓取单个页面（带重试机制）
    
    Returns:
        List[House]: 解析到的房源列表
    """
    results = []
    wait = WebDriverWait(driver, 15)

    try:
        driver.get(url)
    except TimeoutException:
        logger.warning(f"[{district}] 第 {page} 页加载超时")
        raise
    except WebDriverException as e:
        logger.warning(f"[{district}] 第 {page} 页 WebDriver 错误: {e}")
        raise

    # 等待列表出现
    try:
        wait.until(EC.presence_of_element_located(
            (By.CSS_SELECTOR, CARD_CSS)
        ))
    except TimeoutException:
        logger.warning(f"[{district}] 第 {page} 页未出现房源卡片,可能被反爬")
        raise

    # 模拟正常浏览: 滚动 + 随机停留
    smooth_scroll_to_bottom(driver, step=550, pause=0.45)
    human_sleep(1.0, 2.2)

    cards = driver.find_elements(By.CSS_SELECTOR, CARD_CSS)
    # 过滤掉"附近新楼盘"推荐卡(xfitem 不在 .property 里,这里再保险一道)
    cards = [c for c in cards if "xfitem" not in (c.get_attribute("class") or "")]

    page_count = 0
    for c in cards:
        h = parse_card(c, district, page, logger)
        if h:
            results.append(h)
            page_count += 1

    logger.info(f"[{district}] 第 {page} 页解析到 {page_count} 条 (累计 {len(results)})")
    
    # 如果这一页解析到 0 条,且不是第 1 页,通常是翻到尾页了
    if page_count == 0 and page > 1:
        logger.info(f"[{district}] 第 {page} 页无数据,提前结束")
    
    return results


def crawl_one_district(driver: webdriver.Chrome,
                       district: str,
                       base_url: str,
                       max_pages: int,
                       logger: logging.Logger,
                       checkpoint: CheckpointManager) -> List[House]:
    """抓取单个行政区的多页二手房数据（支持断点续爬）。"""
    results: List[House] = []
    
    # 检查是否需要跳过该区域
    if checkpoint.is_district_completed(district):
        logger.info(f"[{district}] 已完成,跳过")
        return []

    for page in range(1, max_pages + 1):
        url = build_page_url(base_url, page)
        logger.info(f"[{district}] 第 {page}/{max_pages} 页 -> {url}")

        # 更新进度
        checkpoint.update_current_progress(district, page)

        # 使用带重试的函数抓取页面
        try:
            page_results = crawl_one_page(driver, url, district, page, logger)
            results.extend(page_results)
        except Exception as e:
            logger.error(f"[{district}] 第 {page} 页抓取失败,即使重试后仍失败: {e}")
            # 保存当前进度，下次可以从这个page开始
            break

        # 如果这一页解析到 0 条,且不是第 1 页,通常是翻到尾页了
        if len(page_results) == 0 and page > 1:
            logger.info(f"[{district}] 第 {page} 页无数据,提前结束")
            break

        # 翻页前随机停留
        human_sleep(2.0, 4.0)

    # 标记该区域完成
    checkpoint.mark_district_complete(district, len(results))
    logger.info(f"[{district}] 完成，共获取 {len(results)} 条数据")
    
    return results


# ============================================================
# 保存
# ============================================================
def save_results(rows: List[House], out_prefix: str) -> None:
    if not rows:
        print("没有可保存的数据。")
        return
    df = pd.DataFrame([asdict(r) for r in rows])
    # tags 是 list,转字符串方便存 CSV/Excel
    df["tags"] = df["tags"].apply(lambda xs: "|".join(xs) if isinstance(xs, list) else "")
    csv_path = f"{out_prefix}.csv"
    xlsx_path = f"{out_prefix}.xlsx"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    try:
        df.to_excel(xlsx_path, index=False)
    except Exception:
        pass
    print(f"已保存 {len(df)} 条 -> {csv_path}")


# ============================================================
# 简单分析: 长沙各城区房价差异
# ============================================================
def quick_analysis(rows: List[House]) -> None:
    if not rows:
        return
    df = pd.DataFrame([asdict(r) for r in rows])
    df = df[df["unit_price"] > 0]
    if df.empty:
        return
    print("\n=== 长沙各城区二手房单价(元/㎡)概况 ===")
    summary = df.groupby("district")["unit_price"].agg(
        样本数="count", 均价="mean", 中位数="median",
        最低="min", 最高="max"
    ).round(0).sort_values("均价", ascending=False)
    print(summary.to_string())
    print("\n=== 各城区总价(万)概况 ===")
    summary2 = df.groupby("district")["total_price"].agg(
        样本数="count", 均价="mean", 中位数="median"
    ).round(1).sort_values("均价", ascending=False)
    print(summary2.to_string())


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="58 同城 长沙二手房 Selenium 爬虫（支持断点续爬和自动重试）"
    )
    parser.add_argument("--districts", nargs="*", default=list(DISTRICTS.keys()),
                        help=f"要爬取的行政区,可多选。可选: {list(DISTRICTS)}")
    parser.add_argument("--pages", type=int, default=5,
                        help="每个区最多翻几页(每页 ~50 条)")
    parser.add_argument("--headless", action="store_true",
                        help="无头模式(后台运行,无浏览器窗口)")
    parser.add_argument("--out", default="cs58_ershoufang",
                        help="输出文件名前缀")
    parser.add_argument("--chromedriver", default=None,
                        help="ChromeDriver 可执行文件路径(留空则使用 PATH 中的)")
    parser.add_argument("--resume", action="store_true",
                        help="从上次中断的位置继续爬取（断点续爬）")
    parser.add_argument("--fresh-start", action="store_true",
                        help="清除断点，从头开始爬取")
    args = parser.parse_args()

    logger = setup_logger()

    # 初始化断点管理器
    checkpoint = CheckpointManager(CHECKPOINT_FILE)
    
    # 处理断点逻辑
    if args.fresh_start:
        checkpoint.clear()
        logger.info("从头开始爬取（已清除断点）")
    elif args.resume:
        logger.info("启用断点续爬模式")
    else:
        # 默认行为：如果有断点则询问用户
        if os.path.exists(CHECKPOINT_FILE):
            completed = checkpoint.state.get("completed_districts", [])
            if completed:
                logger.info(f"发现断点文件，已完成的区域: {completed}")
                choice = input("是否从上次中断处继续? (y/n): ").strip().lower()
                if choice == 'y':
                    args.resume = True
                    logger.info("继续上次的进度")
                else:
                    checkpoint.clear()
                    logger.info("清除断点，重新开始")

    # 校验区域名
    target_districts = []
    for d in args.districts:
        if d not in DISTRICTS:
            logger.warning(f"未知行政区: {d},跳过。支持: {list(DISTRICTS)}")
            continue
        target_districts.append(d)
    if not target_districts:
        logger.error("没有有效的行政区,退出。")
        return

    # 如果使用断点续爬，只保留未完成的区域
    if args.resume:
        remaining = checkpoint.get_remaining_districts(target_districts)
        if not remaining:
            logger.info("所有区域已完成！无需继续爬取")
            return
        logger.info(f"剩余 {len(remaining)} 个区域待爬取: {remaining}")
        target_districts = remaining

    logger.info(f"准备爬取 {len(target_districts)} 个区域: {target_districts}")
    logger.info(f"每个区域爬取 {args.pages} 页")
    logger.info(f"预计总页数: {len(target_districts) * args.pages} 页\n")

    driver = build_driver(headless=args.headless,
                          chromedriver_path=args.chromedriver)

    all_rows: List[House] = []
    try:
        # 先访问一次首页,再注入 cookie
        driver.get(f"{BASE_URL}/")
        time.sleep(2)
        attach_cookies(driver, CURL_COOKIE, domain=".58.com")
        # 注入后刷新一下,让 cookie 生效
        driver.get(f"{BASE_URL}/ershoufang/")
        human_sleep(2, 3)

        for idx, d in enumerate(target_districts, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"开始爬取第 {idx}/{len(target_districts)} 个区域: {d}")
            logger.info(f"{'='*60}\n")
            
            base = DISTRICTS[d]
            rows = crawl_one_district(driver, d, base, args.pages, logger, checkpoint)
            all_rows.extend(rows)
            
            logger.info(f"✓ {d} 区完成，累计获取 {len(all_rows)} 条数据")
            
            # 最后一个区不需要等待
            if idx < len(target_districts):
                logger.info(f"休息 5-9 秒后继续下一个区域...")
                human_sleep(5, 9)
    finally:
        try:
            driver.quit()
        except Exception:
            pass

    save_results(all_rows, args.out)
    quick_analysis(all_rows)
    
    # 显示最终统计
    logger.info(f"\n{'='*60}")
    logger.info(f"爬取完成！总共获取 {len(all_rows)} 条数据")
    logger.info(f"断点文件保存在: {CHECKPOINT_FILE}")
    logger.info(f"如需重新爬取，请使用 --fresh-start 参数")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
