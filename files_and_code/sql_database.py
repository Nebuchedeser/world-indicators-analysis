import sqlite3
import pandas as pd
import sys
import os

class DualLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

# Redirect stdout so everything prints to the log file too
sys.stdout = DualLogger("sql_output.txt")

# ==========================================
# 1. SETUP & PATHS
# ==========================================

# We used os.path to make sure this script runs on all our different laptops 
# without breaking because of different folder structures.
script_dir = os.path.dirname(os.path.abspath(__file__))

def get_file_path(filename):
    return os.path.join(script_dir, filename)

# ==========================================
# 2. DATA PROCESSING LOGIC
# ==========================================

def data_harvesting(file):
    # We added a check here just in case a file is missing
    if not os.path.exists(file):
        print(f"Error: We could not find {file}")
        return pd.DataFrame()

    print(f"We are loading {file}...")
    df = pd.read_csv(file)

    # We dropped rows where 'Year' is NaN because we can't plot them anyway
    df = df.dropna(subset=['Year'])
    return df


def prepare_master_dataset_corrected(dfs, indicator_info):
    # We prepared a master list to hold all our data before pushing to SQL
    master_list = []
    
    # We iterate through our dataframes and add the necessary metadata
    # indicator_info contains tuples: (name, code, unit)
    for df, (short_name, code, unit) in zip(dfs, indicator_info):
        if df.empty: continue
        
        # We explicitly added these columns so our SQL schema 'indicators' table makes sense
        df['Indicator Name'] = short_name
        df['Indicator Code'] = code
        df['Unit'] = unit
        
        # We standardized the column order for clean DB insertion
        df_for_db = df[['Country Code', 'Country Name', 'Region', 'Indicator Code', 'Indicator Name', 'Unit', 'Year', 'Value']].copy()
        
        master_list.append(df_for_db)
    
    if not master_list:
        return pd.DataFrame()

    full_df = pd.concat(master_list, ignore_index=True)
    
    # We ensured Year is an integer (sometimes it loads as a float like 2020.0)
    full_df['Year'] = full_df['Year'].astype(int) 
    
    # We filtered for the latest 10 years to match our analysis in the other script
    max_year = full_df['Year'].max()
    full_df = full_df[full_df['Year'] >= (max_year - 9)]
    
    # Final cleanup before SQL
    full_df = full_df[['Country Code', 'Country Name', 'Region', 'Indicator Code', 'Indicator Name', 'Unit', 'Year', 'Value']].drop_duplicates()
    return full_df

# ==========================================
# 3. DATABASE FUNCTIONS
# ==========================================

def create_database(db_name='world_bank2.db'):
    db_path = os.path.join(script_dir, db_name)
    print(f"\n=== WE ARE CREATING THE DATABASE ({db_name}) ===")
    
    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    # We decided on a Normalized Schema (3NF) to reduce redundancy.
    # Table 1: Countries (Stores static country info)
    c.execute('''CREATE TABLE IF NOT EXISTS countries 
                 (country_id TEXT PRIMARY KEY, country_name TEXT, region TEXT)''')
    
    # Table 2: Indicators (Stores definition of what we are measuring)
    c.execute('''CREATE TABLE IF NOT EXISTS indicators 
                 (indicator_id TEXT PRIMARY KEY, indicator_name TEXT, unit TEXT)''')
    
    # Table 3: Values (The core data, linked by Foreign Keys)
    c.execute('''CREATE TABLE IF NOT EXISTS "values" 
                 (country_id TEXT, indicator_id TEXT, year INTEGER, value REAL,
                 FOREIGN KEY(country_id) REFERENCES countries(country_id),
                 FOREIGN KEY(indicator_id) REFERENCES indicators(indicator_id))''')
                 
    conn.commit()
    print("We successfully created the table structure.")
    return conn

def populate_database(conn, df):
    print("\n=== POPULATING DATABASE ===")
    
    # We used Pandas 'to_sql' because it is much faster than writing manual INSERT loops.
    
    # A. Populating Countries Table
    countries = df[['Country Code', 'Country Name', 'Region']].drop_duplicates()
    countries.columns = ['country_id', 'country_name', 'region']
    countries.to_sql('countries', conn, if_exists='replace', index=False)
    
    # B. Populating Indicators Table
    indicators = df[['Indicator Code', 'Indicator Name', 'Unit']].drop_duplicates()
    indicators.columns = ['indicator_id', 'indicator_name', 'unit']
    indicators.to_sql('indicators', conn, if_exists='replace', index=False)
    
    # C. Populating Values Table
    values = df[['Country Code', 'Indicator Code', 'Year', 'Value']].copy()
    values.columns = ['country_id', 'indicator_id', 'year', 'value']
    values.to_sql('values', conn, if_exists='replace', index=False)
    print("We have inserted all data into the database.")

def run_queries(conn):
    print("\n=== RUNNING THE REQUIRED SQL QUERIES ===")
    
    # Query i: Averages per Region
    print("\n[Query i] Our team calculated Averages per Region:")
    q1 = '''
    SELECT c.region, v.indicator_id, AVG(v.value) as avg_value
    FROM "values" v JOIN countries c ON v.country_id = c.country_id
    GROUP BY c.region, v.indicator_id
    ORDER BY c.region, v.indicator_id;
    '''
    print(pd.read_sql_query(q1, conn))

    # Query ii: 10-Year Rolling Average
    # NOTE: We decided to use Pandas for this. Since SQLite doesn't support easy window functions 
    # for rolling averages without extensions, we used the .rolling() method in Python.
    print("\n[Query ii] 10-Year Rolling Avg (Example: USA):")
    print("We fetched the data via SQL and calculated the rolling mean in Pandas:")
    
    usa_data = pd.read_sql("SELECT * FROM 'values' WHERE country_id='USA'", conn)
    
    def calculate_rolling_avg(df_group):
        df_group = df_group.sort_values('year')
        # We used min_periods=1 so we get results even for the first few years
        df_group['rolling_10y'] = df_group['value'].rolling(10, min_periods=1).mean()
        return df_group

    rolling_avg_df = usa_data.groupby('indicator_id').apply(calculate_rolling_avg)
    print(rolling_avg_df[['indicator_id', 'year', 'value', 'rolling_10y']])

    # Query iii: Top 10 and Bottom 10 Countries
    print("\n[Query iii] We identified the Top 10 European Countries in Renewable Production:")
    q3_top = '''
    SELECT c.country_name, AVG(v.value) as score
    FROM "values" v JOIN countries c ON v.country_id = c.country_id
    WHERE v.year >= (SELECT MAX(year)-9 FROM "values") 
      AND c.region = 'Europe' 
      AND v.indicator_id = 'Renew_Prod'
    GROUP BY c.country_name
    ORDER BY score DESC
    LIMIT 10
    '''
    print(pd.read_sql_query(q3_top, conn))

    print("\n[Query iii] We identified the Bottom 10 European Countries in Renewable Production:")
    q3_bottom = '''
    SELECT c.country_name, AVG(v.value) as score
    FROM "values" v JOIN countries c ON v.country_id = c.country_id
    WHERE v.year >= (SELECT MAX(year)-9 FROM "values") 
      AND c.region = 'Europe' 
      AND v.indicator_id = 'Renew_Prod'
    GROUP BY c.country_name
    ORDER BY score ASC
    LIMIT 10
    '''
    print(pd.read_sql_query(q3_bottom, conn))

# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":
    print("We are starting the database pipeline...")
    
    # We point to the cleaned data folder generated by our main script
    folder_name = 'cleaned_data'
    file_list = ['nuclear_production_cleaned.csv', 'renewable_production_cleaned.csv','renewable_consumption_cleaned.csv', 'gdp_cleaned.csv', 'inflation_cleaned.csv', 'exports_cleaned.csv']
    
    # We mapped the file names to our internal codes and units
    indicator_info = [
        ("Nuclear", "Nuclear_Prod", "% of total",), 
        ("Renew_Prod", "Renew_Prod", "% of total"), 
        ("Renew_Cons", "Renew_Cons", "% of total"), 
        ("GDP", "GDP", "USD"), 
        ("Inflation", "Inflation", "%"), 
        ("Exports", "Exports", "USD")
    ]
    
    try:
        # Loading all 6 datasets
        df1 = data_harvesting(get_file_path(f"{folder_name}/{file_list[0]}"))
        df2 = data_harvesting(get_file_path(f"{folder_name}/{file_list[1]}"))
        df3 = data_harvesting(get_file_path(f"{folder_name}/{file_list[2]}"))
        df4 = data_harvesting(get_file_path(f"{folder_name}/{file_list[3]}"))
        df5 = data_harvesting(get_file_path(f"{folder_name}/{file_list[4]}"))
        df6 = data_harvesting(get_file_path(f"{folder_name}/{file_list[5]}"))        

        dfs = [df1, df2, df3, df4, df5, df6]
        
        # Merging them into a format suitable for the database
        master_df = prepare_master_dataset_corrected(dfs, indicator_info)
        
        if not master_df.empty:
            conn = create_database()
            populate_database(conn, master_df)
            run_queries(conn)
            conn.close()
            print("\nPart 2 (Database) Complete.")
            
    except Exception as e:
        print(f"Critical Error: {e}")