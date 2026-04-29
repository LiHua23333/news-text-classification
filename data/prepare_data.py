"""
数据预处理：THUCNews 标题数据集
功能：
  1. 加载 THUCNews 标题文本数据（14 类）
  2. 数据清洗（去空值、去重、截断长度）
  3. 分层抽样划分 train / val / test
  4. 保存为标准格式
"""
import os
import sys
import re
import random
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, LABELS, LABEL2ID, NUM_CLASSES,
    TRAIN_RATIO, VAL_RATIO, MAX_SAMPLES_PER_CLASS
)

# ======================== 数据加载 ========================

def load_thucnews_titles(data_dir=None):
    """
    加载 THUCNews 标题数据。
    
    支持两种格式：
    1. 按文件夹分类：data/财经/*.txt, data/时政/*.txt ...
    2. 单文件 CSV：colums=[title, label]
    
    如果数据不存在，生成示例数据用于演示。
    """
    csv_path = os.path.join(DATA_DIR, "thucnews_titles.csv")
    
    if os.path.exists(csv_path):
        print(f"[INFO] 从 CSV 加载数据: {csv_path}")
        df = pd.read_csv(csv_path)
        df.columns = ["title", "label"]
        return df
    
    # 尝试从分类文件夹加载
    folder_path = os.path.join(DATA_DIR, "THUCNews")
    if os.path.isdir(folder_path):
        print(f"[INFO] 从文件夹加载数据: {folder_path}")
        return _load_from_folders(folder_path)
    
    # 未找到数据，生成示例数据
    print("[WARN] 未找到 THUCNews 数据集，生成模拟数据用于演示")
    print("[INFO] 请将真实数据放置为:")
    print(f"  - CSV 格式: {csv_path} (columns: title, label)")
    print(f"  - 或文件夹格式: {folder_path}/类别名/*.txt")
    return _generate_demo_data()


def _load_from_folders(folder_path):
    """从 THUCNews 分类文件夹加载标题"""
    records = []
    for label in LABELS:
        label_dir = os.path.join(folder_path, label)
        if not os.path.isdir(label_dir):
            print(f"[WARN] 类别目录不存在: {label_dir}")
            continue
        for fname in os.listdir(label_dir):
            fpath = os.path.join(label_dir, fname)
            if os.path.isfile(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        title = f.readline().strip()
                        if title:
                            records.append({"title": title, "label": label})
                except Exception:
                    continue
    return pd.DataFrame(records)


def _generate_demo_data():
    """
    生成模拟的新闻标题数据（用于代码调试和演示）
    每个类别生成一定数量的样本
    """
    # 每个类别的示例标题模板
    templates = {
        "财经": [
            "央行发布最新货币政策报告强调稳健基调",
            "A股三大指数集体收涨 创业板指涨超2%",
            "多家银行下调存款利率 市场资金面持续宽松",
            "财政部推出新一轮减税降费政策助力中小企业",
            "人民币汇率中间价报6.89 创近三月新高",
            "外资持续流入A股 北向资金单日净买入超百亿",
        ],
        "时政": [
            "全国两会召开在即 各项筹备工作有序推进",
            "国务院常务会议部署稳经济一揽子政策措施",
            "十四五规划纲要发布 明确未来五年发展目标",
            "中央经济工作会议召开 定调明年经济工作",
            "全国政协会议闭幕 委员积极建言献策",
            "新版政府工作报告出炉 聚焦民生热点问题",
        ],
        "社会": [
            "多地出台新规加强电动车安全管理",
            "全国文明城市评选结果揭晓 多城市上榜",
            "高温预警持续 各地采取措施应对热浪",
            "志愿者服务条例下月起正式施行",
            "社区养老新模式获居民好评",
            "暴雨预警升级 多地启动防汛应急响应",
        ],
        "国际": [
            "联合国安理会就中东局势召开紧急会议",
            "G20峰会达成多项共识 聚焦全球经济复苏",
            "欧盟通过新一轮对俄制裁方案",
            "中美元首举行视频会晤就双边关系交换意见",
            "日本宣布核废水排海计划引发国际关注",
            "一带一路国际合作高峰论坛在京举行",
        ],
        "健康": [
            "国家卫健委发布最新新冠防控方案",
            "中医药在抗疫中发挥重要作用获认可",
            "秋冬季流感高发 专家建议及时接种疫苗",
            "全国爱国卫生运动委员会部署健康城市创建",
            "研究发现新靶点或可助力阿尔茨海默症治疗",
            "医保目录更新 多款创新药纳入报销范围",
        ],
        "娱乐": [
            "春节档电影票房突破60亿元创历史新高",
            "热门综艺节目收视率持续走高引发热议",
            "知名歌手巡回演唱会门票一秒售罄",
            "国产动画电影获国际电影节提名",
            "热播电视剧引发全民追剧热潮",
            "音乐节扎堆举办带动文旅消费新热潮",
        ],
        "汽车": [
            "新能源汽车销量再创新高渗透率突破30%",
            "多家车企宣布降价促销抢占市场份额",
            "自动驾驶技术取得新突破 城市道路测试获批",
            "充换电基础设施建设加速推进",
            "国产新能源品牌进军欧洲市场",
            "智能座舱成为汽车行业竞争新焦点",
        ],
        "科技": [
            "国产大飞机C919成功完成商业首飞",
            "量子计算领域取得重大突破 新算法问世",
            "人工智能大模型持续火爆 应用场景不断拓展",
            "5G基站总数突破300万个 覆盖范围持续扩大",
            "国产芯片研发取得新进展 多款产品量产",
            "探月工程四期获批 将开展月球南极探测",
        ],
        "教育": [
            "教育部部署今年高考各项准备工作",
            "双减政策实施一年 学生负担明显减轻",
            "多地公布中小学教师招聘计划",
            "职业教育法修订实施 推动职教高质量发展",
            "高校毕业生就业创业政策礼包持续加码",
            "新课程标准发布 强调核心素养培养",
        ],
        "军事": [
            "解放军在台海方向组织联合军事演习",
            "国产新型驱逐舰正式入列海军",
            "中国空军多型战机赴远海开展实战化训练",
            "国防部回应周边安全形势相关问题",
            "军民融合深度发展取得新成效",
            "全军部队开展实战化练兵比武活动",
        ],
        "旅游": [
            "五一假期国内旅游出游人次创新高",
            "文旅部公布新一批国家级旅游度假区",
            "出境游市场持续回暖 热门航线火爆",
            "乡村旅游成为乡村振兴新引擎",
            "多地推出旅游消费券刺激文旅市场",
            "红色旅游持续升温 年轻游客占比提升",
        ],
        "文化": [
            "故宫博物院推出全新数字化展览",
            "非物质文化遗产保护传承取得显著成效",
            "考古发现重大突破 出土珍贵文物千余件",
            "中国文学作品在海外影响力持续扩大",
            "博物馆热持续升温 年轻人成参观主力",
            "古籍保护修复工作取得阶段性成果",
        ],
        "体育": [
            "中国女排获得世界联赛总决赛亚军",
            "中超联赛新赛季开幕 多支球队更换主场",
            "北京冬奥会遗产持续发挥作用",
            "杭州亚运会中国代表团金牌数创新高",
            "国乒在世乒赛上包揽全部五项冠军",
            "马拉松赛事在全国各地密集举行",
        ],
        "股票": [
            "A股市场放量上涨 沪指站上3300点",
            "创业板注册制改革成效显著",
            "北向资金持续加仓 大金融板块领涨",
            "多家上市公司发布回购计划提振信心",
            "新股破发频现 打新收益持续下降",
            "两融余额突破1.8万亿 创阶段新高",
        ],
    }
    
    records = []
    for label, title_list in templates.items():
        # 每个类别生成 MAX_SAMPLES_PER_CLASS 个样本（通过变换和组合）
        samples = []
        while len(samples) < MAX_SAMPLES_PER_CLASS:
            for title in title_list:
                if len(samples) >= MAX_SAMPLES_PER_CLASS:
                    break
                # 原始样本
                samples.append(title)
                # 简单数据增强：随机截断
                if len(title) > 15 and random.random() < 0.3:
                    cut = random.randint(10, len(title) - 5)
                    samples.append(title[:cut])
        for s in samples:
            records.append({"title": s, "label": label})
    
    random.shuffle(records)
    df = pd.DataFrame(records)
    
    # 保存为 CSV
    csv_path = os.path.join(DATA_DIR, "thucnews_titles.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[INFO] 已生成模拟数据: {csv_path} ({len(df)} 条)")
    return df


# ======================== 数据清洗 ========================

def clean_data(df):
    """数据清洗"""
    print(f"[INFO] 原始数据量: {len(df)}")
    
    # 去除空值
    df = df.dropna(subset=["title", "label"])
    
    # 去除标题过短（<4字）或过长（>100字）的样本
    df = df[df["title"].str.len().between(4, 100)]
    
    # 去除不在标签列表中的样本
    df = df[df["label"].isin(LABELS)]
    
    # 去重
    df = df.drop_duplicates(subset=["title"])
    
    # 每个类别最多取 MAX_SAMPLES_PER_CLASS 条
    df = df.groupby("label", group_keys=False).apply(
        lambda x: x.sample(n=min(len(x), MAX_SAMPLES_PER_CLASS), random_state=42)
    )
    
    df = df.reset_index(drop=True)
    
    # 添加数字标签
    df["label_id"] = df["label"].map(LABEL2ID)
    
    print(f"[INFO] 清洗后数据量: {len(df)}")
    print(f"[INFO] 类别分布:\n{df['label'].value_counts().to_string()}")
    
    return df


# ======================== 数据划分 ========================

def split_data(df):
    """分层划分 train / val / test"""
    # 先划分 train 和 temp (val + test)
    train_df, temp_df = train_test_split(
        df, test_size=(1 - TRAIN_RATIO), 
        stratify=df["label_id"], random_state=42
    )
    # 再从 temp 中划分 val 和 test
    val_ratio_adjusted = VAL_RATIO / (VAL_RATIO + (1 - TRAIN_RATIO - VAL_RATIO))
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - val_ratio_adjusted),
        stratify=temp_df["label_id"], random_state=42
    )
    
    print(f"[INFO] 数据划分: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return train_df, val_df, test_df


# ======================== 主流程 ========================

def main():
    # 设置随机种子
    random.seed(42)
    
    # 加载数据
    df = load_thucnews_titles()
    
    # 清洗
    df = clean_data(df)
    
    # 划分
    train_df, val_df, test_df = split_data(df)
    
    # 保存
    train_df.to_csv(os.path.join(DATA_DIR, "train.csv"), index=False, encoding="utf-8")
    val_df.to_csv(os.path.join(DATA_DIR, "val.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(DATA_DIR, "test.csv"), index=False, encoding="utf-8")
    
    print(f"\n[SUCCESS] 数据预处理完成！")
    print(f"  - 训练集: {os.path.join(DATA_DIR, 'train.csv')}")
    print(f"  - 验证集: {os.path.join(DATA_DIR, 'val.csv')}")
    print(f"  - 测试集: {os.path.join(DATA_DIR, 'test.csv')}")
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    main()
