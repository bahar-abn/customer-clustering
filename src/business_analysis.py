"""
ماژول تحلیل بیزنسی
تفسیر نتایج خوشه‌بندی از دیدگاه کسب‌وکار
"""

import pandas as pd
import numpy as np

def analyze_cluster_business_value(df_with_clusters, feature_columns):
    """
    تحلیل ارزش تجاری هر خوشه
    
    پارامترها:
    df_with_clusters: دیتافریم شامل برچسب خوشه‌ها
    feature_columns: ستون‌های ویژگی
    
    خروجی:
    business_analysis: دیتافریم تحلیل بیزنسی
    """
    
    # محاسبه آمار برای هر خوشه
    cluster_stats = df_with_clusters.groupby('Cluster')[feature_columns].agg([
        'mean', 'std', 'count'
    ]).round(2)
    
    # محاسبه درصد جمعیت هر خوشه
    total_customers = len(df_with_clusters)
    cluster_sizes = df_with_clusters['Cluster'].value_counts().sort_index()
    cluster_percentages = (cluster_sizes / total_customers * 100).round(1)
    
    # ایجاد دیتافریم تحلیل بیزنسی
    business_analysis = pd.DataFrame()
    
    for cluster in sorted(df_with_clusters['Cluster'].unique()):
        cluster_data = df_with_clusters[df_with_clusters['Cluster'] == cluster]
        
        # ویژگی‌های کلیدی خوشه
        analysis = {
            'Cluster_ID': cluster,
            'Size': cluster_sizes[cluster],
            'Percentage': f"{cluster_percentages[cluster]}%",
            'Avg_Income': f"${cluster_data['Annual Income (k$)'].mean():.1f}K",
            'Avg_Spending': f"{cluster_data['Spending Score (1-100)'].mean():.1f}",
            'Avg_Age': f"{cluster_data['Age'].mean():.1f}",
        }
        
        # تحلیل جنسیت
        if 'Gender' in df_with_clusters.columns:
            gender_dist = cluster_data['Gender'].value_counts(normalize=True)
            if 0 in gender_dist.index:
                analysis['Male_Percentage'] = f"{gender_dist.get(0, 0)*100:.0f}%"
            if 1 in gender_dist.index:
                analysis['Female_Percentage'] = f"{gender_dist.get(1, 0)*100:.0f}%"
        
        # تبدیل به دیتافریم
        cluster_df = pd.DataFrame([analysis])
        business_analysis = pd.concat([business_analysis, cluster_df], ignore_index=True)
    
    return business_analysis

def generate_customer_segments_description(business_analysis):
    """
    تولید توضیحات توصیفی برای هر بخش از مشتریان
    
    پارامترها:
    business_analysis: دیتافریم تحلیل بیزنسی
    
    خروجی:
    segment_descriptions: دیکشنری توضیحات هر خوشه
    """
    segment_descriptions = {}
    
    for _, row in business_analysis.iterrows():
        cluster_id = int(row['Cluster_ID'])
        description = []
        
        # تحلیل بر اساس درآمد
        avg_income = float(row['Avg_Income'].replace('$', '').replace('K', ''))
        if avg_income > 70:
            income_level = "درآمد بالا"
        elif avg_income > 40:
            income_level = "درآمد متوسط"
        else:
            income_level = "درآمد پایین"
        description.append(f"🔹 {income_level}")
        
        # تحلیل بر اساس امتیاز خرج کردن
        avg_spending = float(row['Avg_Spending'])
        if avg_spending > 70:
            spending_level = "خرج‌کننده بالا"
        elif avg_spending > 40:
            spending_level = "خرج‌کننده متوسط"
        else:
            spending_level = "خرج‌کننده پایین"
        description.append(f"🔹 {spending_level}")
        
        # تحلیل بر اساس سن
        avg_age = float(row['Avg_Age'])
        if avg_age < 30:
            age_group = "جوان"
        elif avg_age < 50:
            age_group = "میانسال"
        else:
            age_group = "سالمند"
        description.append(f"🔹 گروه سنی: {age_group}")
        
        # تحلیل بر اساس اندازه خوشه
        percentage = float(row['Percentage'].replace('%', ''))
        if percentage > 30:
            segment_size = "بخش بزرگ بازار"
        elif percentage > 15:
            segment_size = "بخش متوسط بازار"
        else:
            segment_size = "بخش کوچک (نیچ مارکت)"
        description.append(f"🔹 {segment_size}")
        
        # نامگذاری استراتژیک خوشه
        if avg_spending > 70 and avg_income > 70:
            segment_name = "💎 مشتریان طلایی (VIP)"
        elif avg_spending > 70 and avg_income <= 40:
            segment_name = "⚠️ مشتریان پرخرج با درآمد پایین (نیازمند مدیریت ریسک)"
        elif avg_spending < 30 and avg_income > 70:
            segment_name = "💼 مشتریان مرفه کم‌خرج (پتانسیل افزایش فروش)"
        elif avg_spending < 30 and avg_age > 50:
            segment_name = "👴 مشتریان سنتی محافظه‌کار"
        elif avg_spending > 70 and avg_age < 30:
            segment_name = "🚀 جوانان پرانرژی و پرخرج"
        else:
            segment_name = f"📊 بخش استاندارد {cluster_id + 1}"
        
        segment_descriptions[cluster_id] = {
            'name': segment_name,
            'description': ' - '.join(description),
            'details': row.to_dict()
        }
    
    return segment_descriptions

def generate_marketing_strategies(segment_descriptions):
    """
    تولید استراتژی‌های بازاریابی برای هر بخش
    
    پارامترها:
    segment_descriptions: دیکشنری توضیحات بخش‌ها
    
    خروجی:
    strategies: دیکشنری استراتژی‌ها
    """
    strategies = {}
    
    for cluster_id, segment_info in segment_descriptions.items():
        details = segment_info['details']
        avg_spending = float(details['Avg_Spending'])
        avg_income = float(details['Avg_Income'].replace('$', '').replace('K', ''))
        avg_age = float(details['Avg_Age'])
        
        strategy = []
        
        # استراتژی قیمت‌گذاری
        if avg_spending > 70:
            strategy.append("💰 قیمت‌گذاری پریمیوم، محصولات لوکس")
        elif avg_spending > 40:
            strategy.append("💵 قیمت‌گذاری رقابتی، تخفیف‌های دوره‌ای")
        else:
            strategy.append("🏷️ قیمت‌گذاری اقتصادی، تخفیف‌های ویژه")
        
        # استراتژی کانال ارتباطی
        if avg_age < 30:
            strategy.append("📱 شبکه‌های اجتماعی، اینستاگرام، تیک‌تاک")
        elif avg_age < 50:
            strategy.append("📧 ایمیل مارکتینگ، لینکدین")
        else:
            strategy.append("📞 تلفن، پیامک، رسانه‌های سنتی")
        
        # استراتژی محصول
        if avg_spending > 70:
            strategy.append("🎁 محصولات جدید، نسخه محدود، لوکس")
        elif avg_spending > 40:
            strategy.append("🛍️ محصولات متنوع، بسته‌های ترکیبی")
        else:
            strategy.append("💰 محصولات ضروری، بسته‌های اقتصادی")
        
        # برنامه وفاداری
        if avg_spending > 70 and avg_income > 70:
            strategy.append("👑 باشگاه مشتریان ویژه، کارت طلایی")
        elif avg_spending > 50:
            strategy.append("⭐ برنامه امتیاز، تخفیف ویژه اعضا")
        else:
            strategy.append("🎯 تخفیف خرید بعدی، کوپن")
        
        strategies[cluster_id] = {
            'segment_name': segment_info['name'],
            'pricing_strategy': strategy[0],
            'communication_channel': strategy[1],
            'product_strategy': strategy[2],
            'loyalty_program': strategy[3],
            'full_strategy': '\n'.join(strategy)
        }
    
    return strategies

def save_business_report(business_analysis, segment_descriptions, strategies, file_path):
    """
    ذخیره گزارش کامل تحلیل بیزنسی
    
    پارامترها:
    business_analysis: دیتافریم تحلیل بیزنسی
    segment_descriptions: توضیحات بخش‌ها
    strategies: استراتژی‌ها
    file_path: مسیر ذخیره
    """
    with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
        # برگه آمار خوشه‌ها
        business_analysis.to_excel(writer, sheet_name='Cluster_Statistics', index=False)
        
        # برگه توضیحات بخش‌ها
        descriptions_df = pd.DataFrame([
            {
                'Cluster_ID': cid,
                'Segment_Name': info['name'],
                'Description': info['description']
            }
            for cid, info in segment_descriptions.items()
        ])
        descriptions_df.to_excel(writer, sheet_name='Segment_Descriptions', index=False)
        
        # برگه استراتژی‌ها
        strategies_df = pd.DataFrame([
            {
                'Cluster_ID': cid,
                'Segment_Name': info['segment_name'],
                'Pricing_Strategy': info['pricing_strategy'],
                'Communication_Channel': info['communication_channel'],
                'Product_Strategy': info['product_strategy'],
                'Loyalty_Program': info['loyalty_program']
            }
            for cid, info in strategies.items()
        ])
        strategies_df.to_excel(writer, sheet_name='Marketing_Strategies', index=False)
    
    print(f"💾 گزارش بیزنسی در {file_path} ذخیره شد")

# مثال استفاده (برای تست)
if __name__ == "__main__":
    print("🧪 تست ماژول تحلیل بیزنسی")