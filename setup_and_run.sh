#!/bin/bash

GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}   🚀 راه‌اندازی کامل پروژه خوشه‌بندی${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# بررسی وجود پایتون
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ پایتون نصب نیست!${NC}"
    echo "لطفاً پایتون 3.8+ را نصب کنید"
    exit 1
fi

# ایجاد پوشه پروژه
if [ ! -d "customer-clustering" ]; then
    echo "📁 ایجاد پوشه پروژه..."
    mkdir -p customer-clustering
fi
cd customer-clustering

# ایجاد محیط مجازی
if [ ! -d "venv" ]; then
    echo "📦 ایجاد محیط مجازی..."
    python3 -m venv venv
    echo -e "${GREEN}✅ محیط مجازی ایجاد شد${NC}"
else
    echo -e "${GREEN}✅ محیط مجازی وجود دارد${NC}"
fi

# فعال‌سازی محیط مجازی
echo "🔌 فعال‌سازی محیط مجازی..."
source venv/bin/activate
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ خطا در فعال‌سازی${NC}"
    exit 1
fi
echo -e "${GREEN}✅ محیط مجازی فعال شد${NC}"

# آپدیت pip
echo "📦 آپدیت pip..."
python -m pip install --upgrade pip > /dev/null
echo -e "${GREEN}✅ pip آپدیت شد${NC}"

# نصب پکیج‌ها
if [ -f "requirements.txt" ]; then
    echo "📦 نصب پکیج‌ها..."
    pip install -r requirements.txt
else
    echo "⚠️ فایل requirements.txt یافت نشد"
    echo "ایجاد فایل requirements.txt..."
    cat > requirements.txt << EOF
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2
jupyter==1.0.0
EOF
    pip install -r requirements.txt
fi

# ایجاد پوشه‌های مورد نیاز
echo "📁 ایجاد ساختار پروژه..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p notebooks
mkdir -p src
mkdir -p outputs/figures
mkdir -p outputs/reports

# ایجاد فایل دیتای نمونه
if [ ! -f "data/raw/customer_data.csv" ]; then
    echo "📊 ایجاد داده نمونه..."
    cat > data/raw/customer_data.csv << EOF
CustomerID,Annual Income (k$),Spending Score (1-100),Age,Gender
1,15,39,19,Male
2,15,81,21,Female
3,16,6,20,Female
4,16,77,23,Female
5,17,40,31,Male
6,17,76,22,Male
7,18,6,35,Female
8,18,94,23,Male
9,19,72,32,Male
10,19,14,40,Female
EOF
fi

# اجرای پروژه
echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}   🎬 شروع اجرای پروژه${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

python main.py

echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}   ✅ اجرا با موفقیت به پایان رسید${NC}"
echo -e "${BLUE}========================================${NC}"

# غیرفعال‌سازی
deactivate

echo ""
echo "📊 خروجی‌ها در پوشه outputs ذخیره شدند"
echo ""