import logging
from Ingestion import Ingestion
from Retriever import Retriever

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    try:
        #Ingestion("ZENSARTECH-StockReport.pdf","PDF")
        Retriever()
    except Exception as e:
        logging.exception("An exception happened during data ingestion.")

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
