
import requests
import pandas as pd
import re
import time
import os
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from datetime import date

BASE_URL = "https://www.automobile.tn"
START_URL = BASE_URL + "/fr/occasion/125"
MAX_PAGES = 3

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

session = requests.Session()
session.headers.update(HEADERS)


def extract_value(pattern, text):
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def extract_number(pattern, text):
    value = extract_value(pattern, text)
    if value:
        return int(re.sub(r"\s", "", value))
    return None


def get_soup(url):
    response = session.get(url, timeout=20)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


def discover_pages():
    soup = get_soup(START_URL)
    pages = [START_URL]

    for a in soup.find_all("a", href=True):
        href = a["href"].split("?")[0].rstrip("/")

        if re.fullmatch(r"/fr/occasion/\d+", href):
            page_url = urljoin(BASE_URL, href)

            if page_url not in pages:
                pages.append(page_url)

    return pages[:MAX_PAGES]


def scrape_links(page_urls):
    all_links = []

    for page_url in page_urls:
        print("Lecture de la page :", page_url)
        soup = get_soup(page_url)

        for a in soup.find_all("a", href=True):
            href = a["href"].split("?")[0]

            if re.fullmatch(r"/fr/occasion/[^/]+/[^/]+/\d+", href):
                full_url = urljoin(BASE_URL, href)

                if full_url not in all_links:
                    all_links.append(full_url)

        time.sleep(1)

    return all_links


def scrape_car(url):
    try:
        soup = get_soup(url)
        text = soup.get_text(" ", strip=True)

        parts = url.rstrip("/").split("/")
        brand = parts[-3].replace("-", " ").title()
        model = parts[-2].replace("-", " ").title()

        date_match = re.search(
            r"Mise en circulation\s+(\d{2})\.(\d{4})",
            text,
            re.IGNORECASE
        )

        year = int(date_match.group(2)) if date_match else None

        car = {
            "brand": brand,
            "model": model,
            "year": year,
            "mileage_km": extract_number(
                r"Kilométrage\s+([\d\s]+)\s*km", text
            ),
            "fuel": extract_value(
                r"Énergie\s+(.+?)\s+Boite vitesse", text
            ),
            "transmission": extract_value(
                r"Boite vitesse\s+(.+?)\s+Puissance fiscale", text
            ),
            "fiscal_power_cv": extract_number(
                r"Puissance fiscale\s+(\d+)\s*cv", text
            ),
            "drivetrain": extract_value(
                r"Transmission\s+(.+?)\s+Carrosserie", text
            ),
            "price_dt": extract_number(
                r"Prix demandé\s+([\d\s]+)\s*DT", text
            ),
            "source_url": url,
            "collection_date": date.today().isoformat()
        }

        print("Annonce récupérée :", brand, model)
        return car

    except requests.RequestException as error:
        print("Erreur :", url, error)
        return None


def main():
    print("Recherche des pages...")
    pages = discover_pages()
    print("Nombre de pages :", len(pages))

    print("\nRecherche des annonces...")
    links = scrape_links(pages)
    print("Nombre d'annonces uniques trouvées :", len(links))

    cars = []

    for link in links:
        car = scrape_car(link)

        if car:
            cars.append(car)

        time.sleep(1.5)

    df = pd.DataFrame(cars)

    if not df.empty:
        df = df.drop_duplicates(subset=["source_url"])

        os.makedirs("data", exist_ok=True)

        output_file = "data/dataset_voitures_tunisie.csv"

        df.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

        print("\nDataset créé :", output_file)
        print(df.to_string(index=False))
        print("\nDimensions :", df.shape)
        print("\nValeurs manquantes :")
        print(df.isnull().sum())

    else:
        print("Aucune annonce récupérée.")


if __name__ == "__main__":
    main()
