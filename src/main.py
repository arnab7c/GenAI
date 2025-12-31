from Ingestion import Ingestion
import logging
# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    try:
        Ingestion("HYD_Ticket.pdf","PDF")
    except ValueError as e:
        logging.error("An exception happened during data ingestion.")

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
