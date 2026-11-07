import pymysql
import os
from dotenv import load_dotenv
load_dotenv()

dbConfig = {
    'host': os.getenv('MYSQL_HOST'),
    'user': os.getenv('MYSQL_USER'),
    'password': os.getenv('MYSQL_PASSWORD'),
    'database': os.getenv('MYSQL_DATABASE'),
    'charset': 'utf8mb4',
    'autocommit': True
}

class Mysql:
    def __init__(self):
        self.conn = pymysql.connect(**dbConfig)
        self.cursor = self.conn.cursor()

    def ensure_connection(self):
        try:
            self.conn.ping(reconnect=True)
        except Exception as e:
            print("⚠️ Reconnecting to MySQL due to ping failure")
            self.conn = pymysql.connect(**dbConfig)
            self.cursor = self.conn.cursor()

    async def do(self, query, params=None):
        try:
            self.ensure_connection()
            self.cursor.execute(query, params or ())
            return list(self.cursor.fetchall())
        except Exception as e:
            print(f"[DB ERROR] {e}")
            raise

    def beginTransaction(self):
        self.conn.begin()

    def commitTransaction(self):
        self.conn.commit()

    def rollbackTransaction(self):
        self.conn.rollback()

    async def close(self):
        try:
            self.cursor.close()
            self.conn.close()
        except:
            pass
