RAW_CSV   = "data/india_aqi_hourly.csv"   # put your downloaded dataset here
CLEAN_CSV = "data/aqi_daily_clean.csv"    # created by 01_prepare_data.py
WIDE_CSV  = "data/pollutants_wide.csv"    # created by 01_prepare_data.py
TEST_SIZE = 0.20                          # last 20% of dates = test set
HORIZON_DAYS = 730                        # 2 years of forecast