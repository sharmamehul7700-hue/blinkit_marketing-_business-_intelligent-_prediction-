import mysql.connector

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="M1e2h3u4l5@",
    database="university_student"
)

print("Connected successfully!")

cursor = conn.cursor()
cursor.execute("SELECT * FROM blinkit_marketing_performance")

for table in cursor:
    print(table)

#my sql connection
import pandas as pd
from sqlalchemy import create_engine

# Load CSV
df = pd.read_csv("blinkit_marketing_performance.csv")

# Create connection
engine = create_engine("mysql+pymysql://root:M1e2h3u4l5%40@localhost/university_student")

# Upload to MySQL
df.to_sql("blinkit_marketing", con=engine, if_exists="replace", index=False)

print("Data uploaded successfully!")
#sql query to read data from MySQL
query = "SELECT * FROM blinkit_marketing"

df = pd.read_sql(query, engine)
print(df.head())