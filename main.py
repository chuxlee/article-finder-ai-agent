import os
import json
import re
import time
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime

import arxiv
import requests
from bs4 import BeautifulSoup
from openai import OpenAI

LM_STUDIO_BASE = "http://localhost:1234/v1"
LLM_MODEL = "qwen/qwen3-4b-2507"
LLM_MAX_TOKENS = 1500
LLM_TEMPERATURE = 0.3


SEMANTIC_SCHOLAR_API_KEY = ""

TOPIC_RU = "влияние диссоциации или рекомбинации молекул воды на процессы переноса в ЭМС (электромагнитная стимуляция)"
TOPIC_EN = "influence of water dissociation or recombination on transport processes in electromagnetic stimulation"
MAX_RESULTS_PER_SOURCE = 5

llm_client = OpenAI(base_url=LM_STUDIO_BASE, api_key="lm-studio")


def call_llm(prompt: str, system: str = "You are a helpful research assistant.") -> str:
    try:
        response = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"LLM error: {e}")
        return ""


def generate_search_queries(topic: str) -> List[str]:
    prompt = f"""Based on the research topic: "{topic}", generate 5 diverse search queries 
in English and Russian suitable for academic databases (arXiv, Crossref, Semantic Scholar, eLibrary).
Include synonyms and alternate phrasings. Return ONLY the plain list, one query per line."""
    result = call_llm(prompt, system="You generate scientific search queries.")
    if not result:
        return [
            "water dissociation recombination electromagnetic stimulation transport",
            "dissociation of water molecules mass transfer EMF",
            "диссоциация молекул воды электромагнитное воздействие перенос",
            "рекомбинация воды процессы переноса электромагнитная стимуляция"
        ]
    queries = [line.strip("-•* ") for line in result.splitlines() if line.strip()]
    return queries[:7]


@dataclass
class Article:
    title: str
    authors: List[str]
    doi: Optional[str]
    url: Optional[str]
    abstract: Optional[str]
    source: str
    raw_text: Optional[str] = None
    analysis: Optional[Dict] = field(default_factory=dict)


def search_arxiv(query: str, max_results: int = MAX_RESULTS_PER_SOURCE) -> List[Article]:
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
    articles = []
    for result in client.results(search):
        doi = None
        for link in result.links:
            if link.title == 'doi':
                doi = link.href
        articles.append(Article(
            title=result.title,
            authors=[a.name for a in result.authors],
            doi=doi,
            url=result.entry_id,
            abstract=result.summary,
            source="arXiv",
        ))
    return articles


def search_crossref(query: str, max_results: int = MAX_RESULTS_PER_SOURCE) -> List[Article]:
    articles = []
    try:
        url = "https://api.crossref.org/works"
        params = {
            "query": query,
            "rows": max_results,
            "filter": "type:journal-article",
        }
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        for item in data['message']['items']:
            title = item.get('title', ['No title'])[0]
            authors = [f"{a.get('given', '')} {a.get('family', '')}" for a in item.get('author', [])]
            doi = item.get('DOI')
            abstract = item.get('abstract')
            url = f"https://doi.org/{doi}" if doi else None
            articles.append(Article(
                title=title,
                authors=authors,
                doi=doi,
                url=url,
                abstract=abstract,
                source="Crossref",
            ))
    except Exception as e:
        print(f"Crossref error: {e}")
    return articles


def search_semantic_scholar(query: str, max_results: int = MAX_RESULTS_PER_SOURCE) -> List[Article]:
    articles = []
    headers = {}
    if SEMANTIC_SCHOLAR_API_KEY:
        headers['x-api-key'] = SEMANTIC_SCHOLAR_API_KEY
    try:
        url = "https://api.semanticscholar.org/graph/v1/paper/search"
        params = {
            "query": query,
            "limit": max_results,
            "fields": "title,authors,externalIds,url,abstract"
        }
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        data = resp.json()
        for paper in data.get('data', []):
            authors = [a['name'] for a in paper.get('authors', [])]
            doi = paper.get('externalIds', {}).get('DOI')
            url = paper.get('url') or (f"https://doi.org/{doi}" if doi else None)
            abstract = paper.get('abstract')
            articles.append(Article(
                title=paper.get('title', 'No title'),
                authors=authors,
                doi=doi,
                url=url,
                abstract=abstract,
                source="Semantic Scholar",
            ))
    except Exception as e:
        print(f"Semantic Scholar error: {e}")
    return articles


def search_elibrary(query: str, max_results: int = MAX_RESULTS_PER_SOURCE) -> List[Article]:
    articles = []
    try:
        params = {
            "query": query,
            "type": "0",
            "lang": "0",
            "sort": "relevance",
            "pagenum": 1,
        }
        headers = {"User-Agent": "Mozilla/5.0 (ResearchBot/0.1)"}
        response = requests.get("https://elibrary.ru/query_results.asp", params=params, headers=headers, timeout=15)
        soup = BeautifulSoup(response.text, 'html.parser')
        items = soup.select("tr[id^='arw']")[:max_results]
        for item in items:
            title_tag = item.select_one("a[href^='item.asp'] b")
            if not title_tag:
                continue
            title = title_tag.get_text(strip=True)
            doi_tag = item.select_one("a[href*='doi.org']")
            doi = doi_tag['href'].split('doi.org/')[-1] if doi_tag else None
            url = f"https://elibrary.ru{item.select_one('a[href^=item.asp]')['href']}" if item.select_one(
                'a[href^=item.asp]') else None
            authors_row = item.select_one("i")
            authors = [a.strip() for a in authors_row.get_text(strip=True).split(',')] if authors_row else []
            abstract_row = item.select_one("span[id*='abstract']")
            abstract = abstract_row.get_text(strip=True) if abstract_row else None
            articles.append(Article(
                title=title,
                authors=authors,
                doi=doi,
                url=url,
                abstract=abstract,
                source="eLibrary",
            ))
        time.sleep(1)
    except Exception as e:
        print(f"eLibrary parsing error: {e}")
    return articles

CYBERLENINKA_API = "https://cyberleninka.ru/api/search"

def search_cyberleninka(query: str, max_results: int = MAX_RESULTS_PER_SOURCE) -> List[Article]:
    articles = []
    try:
        params = {
            "q": query,
            "size": max_results,
            "from": 0,
        }
        headers = {
            "User-Agent": "ResearchAgent/0.1 (mailto:your@email.com)"
        }
        resp = requests.get(CYBERLENINKA_API, params=params, headers=headers, timeout=10)
        data = resp.json()
        for paper in data.get("articles", []):
            title = paper.get("title", "Без названия")
            authors = [a["name"] for a in paper.get("authors", [])]
            doi = paper.get("doi")
            url = f"https://cyberleninka.ru/article/n/{paper['id']}" if paper.get("id") else None
            abstract = paper.get("snippet", "")
            articles.append(Article(
                title=title,
                authors=authors,
                doi=doi,
                url=url,
                abstract=abstract,
                source="CyberLeninka",
            ))
        time.sleep(0.5)
    except Exception as e:
        print(f"CyberLeninka error: {e}")
    return articles


def analyze_article(article: Article) -> Dict:
    full_text = article.raw_text or article.abstract or ""
    if not full_text:
        return {"translated_abstract": "", "summary": "", "relevance": "Нет текста для анализа."}

    max_len = 3000
    text_snippet = full_text[:max_len]

    prompt = f"""Проанализируй научную статью. Выполни:
1. Если статья на английском, переведи аннотацию на русский.
2. Напиши краткое саммари (3-5 предложений).
3. Выдели, как в статье описывается влияние диссоциации/рекомбинации молекул воды на процессы переноса при электромагнитной стимуляции.
Формат ответа:
ПЕРЕВОД: <текст>
САММАРИ: <текст>
ВЛИЯНИЕ НА ПЕРЕНОС: <текст>

Текст (название: {article.title}):
{text_snippet}
"""
    analysis_raw = call_llm(prompt, system="Ты – учёный-материаловед.")

    translation = summary = relevance = ""
    trans_match = re.search(r'ПЕРЕВОД:\s*(.*?)(?=САММАРИ:|$)', analysis_raw, re.DOTALL)
    if trans_match: translation = trans_match.group(1).strip()
    summ_match = re.search(r'САММАРИ:\s*(.*?)(?=ВЛИЯНИЕ НА ПЕРЕНОС:|$)', analysis_raw, re.DOTALL)
    if summ_match: summary = summ_match.group(1).strip()
    rel_match = re.search(r'ВЛИЯНИЕ НА ПЕРЕНОС:\s*(.*?)$', analysis_raw, re.DOTALL)
    if rel_match: relevance = rel_match.group(1).strip()

    return {
        "translated_abstract": translation,
        "summary": summary,
        "relevance": relevance,
    }


def generate_report(articles: List[Article]) -> str:
    report = f"# Отчёт о поиске статей\n"
    report += f"**Тема:** {TOPIC_RU}\n"
    report += f"**Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
    report += f"**Найдено статей:** {len(articles)}\n\n---\n\n"
    for i, art in enumerate(articles, 1):
        report += f"## {i}. {art.title}\n"
        report += f"**Авторы:** {', '.join(art.authors)}\n"
        if art.doi:
            report += f"**DOI:** [{art.doi}](https://doi.org/{art.doi})\n"
        if art.url:
            report += f"**Прямая ссылка:** {art.url}\n"
        report += f"**База:** {art.source}\n\n"
        analysis = art.analysis
        if analysis:
            if analysis.get('translated_abstract'):
                report += f"**Перевод аннотации:** {analysis['translated_abstract']}\n\n"
            if analysis.get('summary'):
                report += f"**Краткое содержание:** {analysis['summary']}\n\n"
            if analysis.get('relevance'):
                report += f"**Влияние диссоциации/рекомбинации на перенос:** {analysis['relevance']}\n\n"
        report += "---\n\n"
    return report


class FreeResearchAgent:
    def __init__(self):
        self.queries_en = []
        self.queries_ru = []
        self.articles: List[Article] = []

    def run(self):
        print("Генерация запросов...")
        self.queries_en = generate_search_queries(TOPIC_EN)
        self.queries_ru = generate_search_queries(TOPIC_RU)
        print("Запросы:\n" + "\n".join(self.queries_en + self.queries_ru))

        all_articles = []
        sources = [
            ("arXiv", search_arxiv, self.queries_en),
            ("Crossref", search_crossref, self.queries_en),
            ("Semantic Scholar", search_semantic_scholar, self.queries_en),
            ("eLibrary", search_elibrary, self.queries_ru),
            ("CyberLeninka", search_cyberleninka, self.queries_ru),
        ]

        for name, func, queries in sources:
            print(f"\nПоиск в {name}...")
            for query in queries[:3]:
                try:
                    articles = func(query, MAX_RESULTS_PER_SOURCE)
                    print(f"  Запрос '{query[:60]}...' -> {len(articles)} статей")
                    all_articles.extend(articles)
                except Exception as e:
                    print(f"  Ошибка: {e}")
                time.sleep(0.3)

        unique = {}
        for art in all_articles:
            key = art.doi or art.title.lower()
            if key not in unique:
                unique[key] = art
        self.articles = list(unique.values())
        print(f"\nУникальных статей: {len(self.articles)}")

        print("\nАнализ LLM...")
        for idx, article in enumerate(self.articles, 1):
            print(f"  [{idx}/{len(self.articles)}] {article.title[:80]}...")
            article.analysis = analyze_article(article)
            time.sleep(0.2)

        self.save_results()

    def save_results(self):
        json_data = [{
            "title": art.title,
            "authors": art.authors,
            "doi": art.doi,
            "url": art.url,
            "source": art.source,
            "abstract": art.abstract,
            "analysis": art.analysis,
        } for art in self.articles]
        with open("research_results.json", "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        report = generate_report(self.articles)
        with open("research_report.md", "w", encoding="utf-8") as f:
            f.write(report)
        print("\nРезультаты сохранены: research_results.json, research_report.md")
        print("Готово.")


if __name__ == "__main__":
    agent = FreeResearchAgent()
    agent.run()