"""
employee_analysis_complete.py
------------------------------
Employee Dataset Analysis — Create, Clean, Analyze, Visualize
Author : Pranaya Jinka

HOW TO USE IN GOOGLE COLAB:
  Step 1: Upload this file to Colab
  Step 2: Run:  exec(open('employee_analysis_complete.py').read())
  Done!  Dataset is auto-created, cleaned, analyzed and charts saved.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
#  SETTINGS
# ─────────────────────────────────────────
CSV_FILE   = 'employees.csv'
PLOT_FILE  = 'analysis_dashboard.png'

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   '#f8f9fa',
    'axes.grid':        True,
    'grid.alpha':       0.4,
    'font.family':      'DejaVu Sans',
    'axes.spines.top':  False,
    'axes.spines.right':False,
})
COLORS = ['#4361ee','#3a0ca3','#7209b7','#f72585','#4cc9f0']


def sep(title=''):
    line = '=' * 60
    print(f'\n{line}')
    if title:
        print(f'  {title}')
        print(line)


# ══════════════════════════════════════════
#  STEP 0 — CREATE SAMPLE DATASET
# ══════════════════════════════════════════
sep('STEP 0: CREATING SAMPLE DATASET')

import random
random.seed(42)
np.random.seed(42)

n = 200
departments = ['Engineering', 'Marketing', 'Sales', 'HR', 'Finance']
cities      = ['Hyderabad', 'Bangalore', 'Mumbai', 'Delhi', 'Chennai']
genders     = ['Male', 'Female']

data = {
    'EmployeeID':       [f'E{1000+i}' for i in range(n)],
    'Name':             [f'Employee_{i}' for i in range(n)],
    'Age':              np.random.randint(22, 58, n).tolist(),
    'Gender':           [random.choice(genders) for _ in range(n)],
    'Department':       [random.choice(departments) for _ in range(n)],
    'City':             [random.choice(cities) for _ in range(n)],
    'Salary':           np.random.randint(30000, 150000, n).tolist(),
    'YearsExperience':  np.random.randint(0, 30, n).tolist(),
    'PerformanceScore': np.random.randint(1, 6, n).tolist(),
    'Joined':           pd.date_range('2010-01-01', periods=n, freq='ME').strftime('%Y-%m-%d').tolist(),
}

df_raw = pd.DataFrame(data)

# Inject dirty data intentionally
dirty_idx = random.sample(range(n), 15)
df_raw.loc[dirty_idx[:5],   'Salary']           = None   # missing salary
df_raw.loc[dirty_idx[5:10], 'Age']              = None   # missing age
df_raw.loc[dirty_idx[10:13],'Department']       = None   # missing dept
df_raw.loc[dirty_idx[13:],  'PerformanceScore'] = -1     # invalid score

df_raw.to_csv(CSV_FILE, index=False)
print(f'Dataset created : {CSV_FILE}')
print(f'Total rows      : {len(df_raw)}')
print(f'Columns         : {list(df_raw.columns)}')
print(f'Dirty data added: 5 missing Salary, 5 missing Age, 3 missing Dept, 2 invalid Score')


# ══════════════════════════════════════════
#  STEP 1 — LOAD
# ══════════════════════════════════════════
sep('STEP 1: LOAD DATA')

df = pd.read_csv(CSV_FILE)
print(f'Loaded  : {CSV_FILE}')
print(f'Shape   : {df.shape[0]} rows x {df.shape[1]} columns')
print('\nFirst 5 rows:')
print(df.head().to_string())
print('\nData types:')
print(df.dtypes.to_string())


# ══════════════════════════════════════════
#  STEP 2 — INSPECT DATA QUALITY
# ══════════════════════════════════════════
sep('STEP 2: DATA QUALITY CHECK')

missing     = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
quality_df  = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print('Missing values per column:')
print(quality_df[quality_df['Missing Count'] > 0].to_string())

print(f'\nDuplicate rows                      : {df.duplicated().sum()}')
print(f'Invalid PerformanceScore (<1 or >5) : {((df["PerformanceScore"] < 1) | (df["PerformanceScore"] > 5)).sum()}')
print(f'Negative Salary rows                : {(df["Salary"] < 0).sum()}')

print('\nBasic stats (BEFORE cleaning):')
print(df[['Age','Salary','YearsExperience','PerformanceScore']].describe().round(2).to_string())


# ══════════════════════════════════════════
#  STEP 3 — CLEAN DATA
# ══════════════════════════════════════════
sep('STEP 3: DATA CLEANING')

original_len = len(df)

# 3a. Fix datetime
df['Joined'] = pd.to_datetime(df['Joined'])
print('Converted  : Joined -> datetime')

# 3b. Fill missing Salary with department median
filled_salary = df['Salary'].isnull().sum()
dept_median   = df.groupby('Department')['Salary'].transform('median')
df['Salary']  = df['Salary'].fillna(dept_median)
print(f'Filled     : {filled_salary} missing Salary values with department median')

# 3c. Fill missing Age with overall median
filled_age = df['Age'].isnull().sum()
df['Age']  = df['Age'].fillna(df['Age'].median())
print(f'Filled     : {filled_age} missing Age values with overall median')

# 3d. Fill missing Department with mode
filled_dept    = df['Department'].isnull().sum()
df['Department']= df['Department'].fillna(df['Department'].mode()[0])
print(f'Filled     : {filled_dept} missing Department values with mode')

# 3e. Remove invalid PerformanceScore
invalid_score  = ((df['PerformanceScore'] < 1) | (df['PerformanceScore'] > 5)).sum()
df = df[(df['PerformanceScore'] >= 1) & (df['PerformanceScore'] <= 5)]
print(f'Removed    : {invalid_score} rows with invalid PerformanceScore')

# 3f. Remove duplicates
dupes = df.duplicated().sum()
df    = df.drop_duplicates()
print(f'Removed    : {dupes} duplicate rows')

# 3g. Fix data types
df['Age']              = df['Age'].astype(int)
df['Salary']           = df['Salary'].astype(int)
df['PerformanceScore'] = df['PerformanceScore'].astype(int)
print('Converted  : Age, Salary, PerformanceScore -> int')

# 3h. Derived columns
df['SalaryBand'] = pd.cut(df['Salary'],
    bins=[0, 50000, 80000, 110000, 200000],
    labels=['Entry', 'Mid', 'Senior', 'Executive'])

df['AgeGroup'] = pd.cut(df['Age'],
    bins=[0, 30, 40, 50, 100],
    labels=['20s', '30s', '40s', '50+'])

df['ExpGroup'] = pd.cut(df['YearsExperience'],
    bins=[0, 5, 10, 20, 30],
    labels=['0-5 yrs', '6-10 yrs', '11-20 yrs', '21-30 yrs'],
    include_lowest=True)

df['YearsJoined'] = df['Joined'].dt.year
print('Added cols : SalaryBand, AgeGroup, ExpGroup, YearsJoined')

print(f'\nRows before: {original_len}  |  Rows after: {len(df)}  |  Removed: {original_len - len(df)}')
remaining_missing = df.isnull().sum().sum()
print(f'Missing values remaining: {remaining_missing}')

print('\nClean data sample:')
print(df[['EmployeeID','Age','Gender','Department','City','Salary','PerformanceScore','SalaryBand','AgeGroup']].head(5).to_string())


# ══════════════════════════════════════════
#  STEP 4 — SUMMARY STATISTICS
# ══════════════════════════════════════════
sep('STEP 4: SUMMARY STATISTICS')

print('Overall numeric summary (AFTER cleaning):')
print(df[['Age','Salary','YearsExperience','PerformanceScore']].describe().round(2).to_string())

sep('Salary by Department')
dept_stats = df.groupby('Department')['Salary'].agg(
    Count='count', Mean='mean', Median='median', Min='min', Max='max', Std='std'
).round(0).astype(int)
print(dept_stats.to_string())

sep('Avg Salary by Gender')
print(df.groupby('Gender')['Salary'].mean().round(0).astype(int).to_string())

sep('Performance Score Distribution')
print(df['PerformanceScore'].value_counts().sort_index().to_string())

sep('Headcount by City')
print(df['City'].value_counts().to_string())

sep('Salary Band Distribution')
print(df['SalaryBand'].value_counts().sort_index().to_string())

sep('Avg Salary by Experience Group')
print(df.groupby('ExpGroup', observed=True)['Salary'].mean().round(0).astype(int).to_string())

sep('Top 5 Highest Paid Employees')
print(df.nlargest(5,'Salary')[['EmployeeID','Name','Department','City','Salary','PerformanceScore']].to_string(index=False))

sep('Departments with Avg Performance > 3')
high_perf = df.groupby('Department')['PerformanceScore'].mean().round(2)
print(high_perf[high_perf > 3].to_string())

sep('Correlation Matrix')
print(df[['Age','Salary','YearsExperience','PerformanceScore']].corr().round(3).to_string())


# ══════════════════════════════════════════
#  STEP 5 — KEY INSIGHTS
# ══════════════════════════════════════════
sep('STEP 5: KEY INSIGHTS')

top_dept      = dept_stats['Mean'].idxmax()
top_salary    = dept_stats['Mean'].max()
bottom_dept   = dept_stats['Mean'].idxmin()
bottom_salary = dept_stats['Mean'].min()
gender_gap    = df.groupby('Gender')['Salary'].mean()
top_city      = df.groupby('City')['Salary'].mean().idxmax()
corr_exp_sal  = df['YearsExperience'].corr(df['Salary'])

print(f'  Total employees     : {len(df)}')
print(f'  Avg age             : {df["Age"].mean():.1f} years')
print(f'  Avg salary          : INR {int(df["Salary"].mean()):,}')
print(f'  Highest paying dept : {top_dept} (avg INR {top_salary:,})')
print(f'  Lowest paying dept  : {bottom_dept} (avg INR {bottom_salary:,})')
print(f'  Gender salary gap   : Male INR {int(gender_gap.get("Male",0)):,}  vs  Female INR {int(gender_gap.get("Female",0)):,}')
print(f'  City with highest   : {top_city}')
print(f'  Exp-Salary corr     : {corr_exp_sal:.3f}  ({"positive" if corr_exp_sal > 0 else "negative"} relationship)')
top_score_dept = df.groupby('Department')['PerformanceScore'].mean().idxmax()
print(f'  Best performing dept: {top_score_dept}')
print(f'  Most employees in   : {df["City"].value_counts().idxmax()}')


# ══════════════════════════════════════════
#  STEP 6 — VISUALIZATIONS (9 Charts)
# ══════════════════════════════════════════
sep('STEP 6: GENERATING CHARTS')

fig = plt.figure(figsize=(18, 14))
fig.suptitle('Employee Dataset — Analysis Dashboard', fontsize=18, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# Chart 1 — Salary by Department
ax1 = fig.add_subplot(gs[0, 0])
dept_mean = df.groupby('Department')['Salary'].mean().sort_values(ascending=False)
bars = ax1.bar(dept_mean.index, dept_mean.values, color=COLORS, edgecolor='white', linewidth=0.8)
ax1.set_title('Avg Salary by Department', fontweight='bold')
ax1.set_ylabel('Salary (INR)')
ax1.set_xticklabels(dept_mean.index, rotation=20, ha='right', fontsize=9)
for bar in bars:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
             f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=8)

# Chart 2 — Salary Distribution
ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(df['Salary'], bins=20, color=COLORS[0], edgecolor='white', linewidth=0.6, alpha=0.85)
ax2.axvline(df['Salary'].mean(),   color='red',    linestyle='--', linewidth=1.5, label=f'Mean: {int(df["Salary"].mean()):,}')
ax2.axvline(df['Salary'].median(), color='orange', linestyle='--', linewidth=1.5, label=f'Median: {int(df["Salary"].median()):,}')
ax2.set_title('Salary Distribution', fontweight='bold')
ax2.set_xlabel('Salary (INR)')
ax2.set_ylabel('Count')
ax2.legend(fontsize=8)

# Chart 3 — Gender Pie
ax3 = fig.add_subplot(gs[0, 2])
gender_counts = df['Gender'].value_counts()
ax3.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%',
        colors=[COLORS[0], COLORS[3]], startangle=90,
        wedgeprops={'edgecolor':'white','linewidth':1.5})
ax3.set_title('Gender Distribution', fontweight='bold')

# Chart 4 — Performance Score
ax4 = fig.add_subplot(gs[1, 0])
perf = df['PerformanceScore'].value_counts().sort_index()
ax4.bar(perf.index.astype(str), perf.values, color=COLORS[2], edgecolor='white', linewidth=0.8)
ax4.set_title('Performance Score Distribution', fontweight='bold')
ax4.set_xlabel('Score (1=Low  5=High)')
ax4.set_ylabel('Employees')
for i, v in enumerate(perf.values):
    ax4.text(i, v + 0.3, str(v), ha='center', fontweight='bold', fontsize=9)

# Chart 5 — Salary by City
ax5 = fig.add_subplot(gs[1, 1])
city_sal = df.groupby('City')['Salary'].mean().sort_values()
ax5.barh(city_sal.index, city_sal.values, color=COLORS[4], edgecolor='white', linewidth=0.8)
ax5.set_title('Avg Salary by City', fontweight='bold')
ax5.set_xlabel('Salary (INR)')
for i, v in enumerate(city_sal.values):
    ax5.text(v + 300, i, f'{int(v):,}', va='center', fontsize=8)

# Chart 6 — Experience vs Salary (scatter)
ax6 = fig.add_subplot(gs[1, 2])
sc = ax6.scatter(df['YearsExperience'], df['Salary'],
                 c=df['PerformanceScore'], cmap='RdYlGn',
                 alpha=0.65, s=40, edgecolors='none')
plt.colorbar(sc, ax=ax6, label='Perf Score', shrink=0.85)
m, b = np.polyfit(df['YearsExperience'], df['Salary'], 1)
x_line = np.linspace(df['YearsExperience'].min(), df['YearsExperience'].max(), 100)
ax6.plot(x_line, m*x_line + b, 'r--', linewidth=1.5, alpha=0.8, label='Trend')
ax6.set_title('Experience vs Salary', fontweight='bold')
ax6.set_xlabel('Years of Experience')
ax6.set_ylabel('Salary (INR)')
ax6.legend(fontsize=8)

# Chart 7 — Salary Band by Department
ax7 = fig.add_subplot(gs[2, 0])
band_dept = df.groupby(['Department','SalaryBand'], observed=True).size().unstack(fill_value=0)
band_dept.plot(kind='bar', ax=ax7, color=COLORS[:len(band_dept.columns)],
               edgecolor='white', linewidth=0.6, width=0.7)
ax7.set_title('Salary Band by Department', fontweight='bold')
ax7.set_xlabel('')
ax7.set_xticklabels(band_dept.index, rotation=20, ha='right', fontsize=9)
ax7.legend(title='Band', fontsize=8, title_fontsize=8)

# Chart 8 — Headcount by Age Group
ax8 = fig.add_subplot(gs[2, 1])
age_grp = df['AgeGroup'].value_counts().sort_index()
ax8.bar(age_grp.index.astype(str), age_grp.values, color=COLORS[1], edgecolor='white', linewidth=0.8)
ax8.set_title('Headcount by Age Group', fontweight='bold')
ax8.set_xlabel('Age Group')
ax8.set_ylabel('Employees')
for i, v in enumerate(age_grp.values):
    ax8.text(i, v + 0.3, str(v), ha='center', fontweight='bold', fontsize=9)

# Chart 9 — Avg Salary by Age Group (line)
ax9 = fig.add_subplot(gs[2, 2])
age_sal = df.groupby('AgeGroup', observed=True)['Salary'].mean()
ax9.plot(age_sal.index.astype(str), age_sal.values,
         marker='o', color=COLORS[3], linewidth=2.5,
         markersize=8, markerfacecolor='white', markeredgewidth=2)
ax9.fill_between(range(len(age_sal)), age_sal.values, alpha=0.12, color=COLORS[3])
ax9.set_xticks(range(len(age_sal)))
ax9.set_xticklabels(age_sal.index.astype(str))
ax9.set_title('Avg Salary by Age Group', fontweight='bold')
ax9.set_ylabel('Salary (INR)')
for i, v in enumerate(age_sal.values):
    ax9.text(i, v + 300, f'{int(v):,}', ha='center', fontsize=8)

plt.savefig(PLOT_FILE, dpi=150, bbox_inches='tight')
print(f'Dashboard saved as: {PLOT_FILE}')
plt.show()

sep('DONE')
print(f'  Script   : employee_analysis_complete.py')
print(f'  Dataset  : {CSV_FILE}  ({len(df)} rows)')
print(f'  Charts   : {PLOT_FILE}  (9 charts)')
print('  All steps complete!')
