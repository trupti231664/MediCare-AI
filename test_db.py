from db_config import get_db_connection

connection = get_db_connection()

if connection:
    print("MediCare AI is connected to MySQL!")

    cursor = connection.cursor()
    cursor.execute("SHOW TABLES")

    for table in cursor.fetchall():
        print(table)

    cursor.close()
    connection.close()