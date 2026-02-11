"""
ماژول مصورسازی
شامل توابع رسم نمودارهای مختلف برای تحلیل خوشه‌بندی
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
import os

# تنظیم استایل نمودارها
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def plot_elbow_method(inertia_values, max_k, save_path=None):
    """
    رسم نمودار Elbow برای تعیین تعداد بهینه خوشه
    
    پارامترها:
    inertia_values: لیست مقادیر اینرسی
    max_k: حداکثر تعداد خوشه
    save_path: مسیر ذخیره نمودار
    """
    plt.figure(figsize=(10, 6))
    
    # رسم خط
    k_values = range(2, max_k + 1)
    plt.plot(k_values, inertia_values, 'bo-', linewidth=2, markersize=8)
    
    # پیدا کردن نقطه آرنج (با مشتق دوم)
    deltas = np.diff(inertia_values)
    delta_deltas = np.diff(deltas)
    elbow_point = np.argmax(delta_deltas) + 2
    
    # مشخص کردن نقطه آرنج
    plt.axvline(x=elbow_point, color='red', linestyle='--', alpha=0.7, 
                label=f'نقطه آرنج: k={elbow_point}')
    
    plt.xlabel('تعداد خوشه‌ها (k)', fontsize=12)
    plt.ylabel('مقدار اینرسی', fontsize=12)
    plt.title('روش آرنج (Elbow Method) برای تعیین تعداد بهینه خوشه', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 نمودار Elbow در {save_path} ذخیره شد")
    
    plt.show()

def plot_silhouette_scores(silhouette_scores, max_k, optimal_k, save_path=None):
    """
    رسم نمودار امتیازات Silhouette
    
    پارامترها:
    silhouette_scores: لیست امتیازات silhouette
    max_k: حداکثر تعداد خوشه
    optimal_k: تعداد بهینه خوشه
    save_path: مسیر ذخیره نمودار
    """
    plt.figure(figsize=(10, 6))
    
    k_values = range(2, max_k + 1)
    bars = plt.bar(k_values, silhouette_scores, alpha=0.7)
    
    # رنگ‌آمیزی خاص برای k بهینه
    for i, (k, bar) in enumerate(zip(k_values, bars)):
        if k == optimal_k:
            bar.set_color('red')
            bar.set_alpha(0.9)
    
    plt.xlabel('تعداد خوشه‌ها (k)', fontsize=12)
    plt.ylabel('امتیاز Silhouette', fontsize=12)
    plt.title('امتیاز Silhouette برای تعداد مختلف خوشه', fontsize=14)
    plt.axhline(y=max(silhouette_scores), color='green', linestyle='--', 
                alpha=0.5, label=f'بهترین امتیاز: {max(silhouette_scores):.4f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 نمودار Silhouette در {save_path} ذخیره شد")
    
    plt.show()

def plot_dendrogram(linkage_matrix, save_path=None):
    """
    رسم دندروگرام برای خوشه‌بندی سلسله‌مراتبی
    
    پارامترها:
    linkage_matrix: ماتریس اتصال
    save_path: مسیر ذخیره نمودار
    """
    plt.figure(figsize=(12, 8))
    
    # رسم دندروگرام
    dendrogram(linkage_matrix,
               truncate_mode='level',
               p=5,
               leaf_rotation=90,
               leaf_font_size=10,
               show_contracted=True)
    
    plt.title('دندروگرام خوشه‌بندی سلسله‌مراتبی', fontsize=14)
    plt.xlabel('نمونه‌ها', fontsize=12)
    plt.ylabel('فاصله', fontsize=12)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 دندروگرام در {save_path} ذخیره شد")
    
    plt.show()

def plot_clusters_2d(data, labels, feature1, feature2, 
                     feature1_name='ویژگی ۱', feature2_name='ویژگی ۲', 
                     save_path=None):
    """
    نمایش خوشه‌ها در فضای دوبعدی
    
    پارامترها:
    data: داده‌ها
    labels: برچسب خوشه‌ها
    feature1, feature2: ایندکس ویژگی‌ها
    feature1_name, feature2_name: نام ویژگی‌ها
    save_path: مسیر ذخیره نمودار
    """
    plt.figure(figsize=(12, 8))
    
    # تبدیل به دیتافریم برای رسم آسان‌تر
    df_plot = pd.DataFrame(data)
    df_plot['Cluster'] = labels
    
    # رسم نقاط
    scatter = plt.scatter(df_plot[feature1], df_plot[feature2], 
                         c=df_plot['Cluster'], cmap='viridis', 
                         s=100, alpha=0.7, edgecolors='w', linewidth=0.5)
    
    plt.xlabel(feature1_name, fontsize=12)
    plt.ylabel(feature2_name, fontsize=12)
    plt.title('نمایش خوشه‌ها در فضای دوبعدی', fontsize=14)
    
    # اضافه کردن legend
    legend1 = plt.legend(*scatter.legend_elements(), 
                        title="خوشه‌ها", loc="best")
    plt.gca().add_artist(legend1)
    
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 نمودار خوشه‌ها در {save_path} ذخیره شد")
    
    plt.show()

def plot_cluster_profiles(cluster_stats, feature_columns, save_path=None):
    """
    رسم پروفایل خوشه‌ها (نمودار رادار یا میله‌ای)
    
    پارامترها:
    cluster_stats: آمار خوشه‌ها
    feature_columns: ستون‌های ویژگی
    save_path: مسیر ذخیره نمودار
    """
    # استخراج میانگین‌ها
    means = cluster_stats.xs('mean', axis=1, level=1)
    
    # رسم نمودار میله‌ای گروهی
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(feature_columns))
    width = 0.15
    
    for i, cluster_idx in enumerate(means.index):
        offset = width * (i - len(means.index)/2)
        ax.bar(x + offset, means.loc[cluster_idx], width, 
               label=f'خوشه {cluster_idx}', alpha=0.8)
    
    ax.set_xlabel('ویژگی‌ها', fontsize=12)
    ax.set_ylabel('میانگین (مقیاس‌سازی شده)', fontsize=12)
    ax.set_title('مقایسه میانگین ویژگی‌ها در خوشه‌های مختلف', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(feature_columns, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 نمودار پروفایل خوشه‌ها در {save_path} ذخیره شد")
    
    plt.show()

def plot_pairplot(data, labels, feature_columns, feature_names, save_path=None):
    """
    رسم Pairplot برای نمایش روابط بین ویژگی‌ها
    
    پارامترها:
    data: داده‌ها
    labels: برچسب خوشه‌ها
    feature_columns: ستون‌های ویژگی
    feature_names: نام‌های نمایشی ویژگی‌ها
    save_path: مسیر ذخیره نمودار
    """
    df_pair = pd.DataFrame(data, columns=feature_columns)
    df_pair['Cluster'] = labels
    
    # تغییر نام ستون‌ها برای نمایش بهتر
    name_mapping = dict(zip(feature_columns, feature_names))
    df_pair = df_pair.rename(columns=name_mapping)
    
    g = sns.pairplot(df_pair, hue='Cluster', palette='viridis', 
                     diag_kind='hist', plot_kws={'alpha': 0.6, 's': 50})
    g.fig.suptitle('نمودار Pairplot - روابط بین ویژگی‌ها', y=1.02, fontsize=14)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 نمودار Pairplot در {save_path} ذخیره شد")
    
    plt.show()

# مثال استفاده (برای تست)
if __name__ == "__main__":
    print("🧪 تست ماژول مصورسازی")