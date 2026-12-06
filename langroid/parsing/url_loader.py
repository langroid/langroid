import asyncio
import inspect
import logging
import os
import re
from abc import ABC, abstractmethod
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

import markdownify as md
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from langroid.exceptions import LangroidImportError
from langroid.mytypes import DocMetaData, Document
from langroid.parsing.document_parser import DocumentParser, ImagePdfParser
from langroid.parsing.document_url import fetch_configured_url
from langroid.parsing.parser import Parser, ParsingConfig

if TYPE_CHECKING:
    from firecrawl import Firecrawl

    try:
        from crawl4ai import CrawlResult
        from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
        from crawl4ai.content_scraping_strategy import ContentScrapingStrategy
        from crawl4ai.deep_crawling import DeepCrawlStrategy
        from crawl4ai.extraction_strategy import ExtractionStrategy
        from crawl4ai.markdown_generation_strategy import MarkdownGenerationStrategy
    except ImportError:
        raise LangroidImportError("crawl4ai", "crawl4ai")

load_dotenv()

logging.getLogger("url_loader").setLevel(logging.WARNING)


def _limit_hint(e: Exception, config: ParsingConfig) -> str:
    """Actionable suffix for a URL-fetch error caused by the configured limits.

    Returns an empty string for errors unrelated to the limits.
    """
    import requests
    from urllib3.exceptions import TimeoutError as Urllib3TimeoutError

    timed_out = isinstance(e, requests.exceptions.Timeout) or (
        # requests wraps read-timeouts during streamed body reads in
        # ConnectionError, not Timeout
        isinstance(e, requests.exceptions.ConnectionError)
        and any(isinstance(arg, Urllib3TimeoutError) for arg in e.args)
    )
    if timed_out:
        return (
            "; if the server is just slow, increase "
            f"ParsingConfig.url_connect_timeout (now {config.url_connect_timeout}s)"
            f" / url_read_timeout (now {config.url_read_timeout}s)"
        )
    return ""


# Base crawler config and specific configurations
class BaseCrawlerConfig(BaseSettings):
    """Base configuration for web crawlers."""

    parser: Optional[Parser] = None


class TrafilaturaConfig(BaseCrawlerConfig):
    """Configuration for Trafilatura crawler."""

    threads: int = 4
    format: str = "markdown"  # or "xml" or "txt"


class FirecrawlConfig(BaseCrawlerConfig):
    """Configuration for Firecrawl crawler.

    Attributes:
        api_key: Firecrawl API key, read from `FIRECRAWL_API_KEY` if not set.
        mode: `scrape` (scrape each URL) or `crawl` (crawl from one URL).
        params: Extra options passed to the Firecrawl SDK (`scrape` or
            `start_crawl`). camelCase keys from the v1 API, such as
            `onlyMainContent` or `waitFor`, are converted to snake_case.
            Options renamed in v2 (e.g. `maxDepth`) need their v2 name.
            Conversion applies to top-level names only: names nested
            inside an option, such as an `actions` entry, need their v2
            spelling, since a nested dict may instead be user data (a
            JSON extraction schema, a `headers` map) whose keys must
            reach Firecrawl unchanged.
        timeout: Per-page timeout in milliseconds.
        api_url: Base URL of a self-hosted Firecrawl instance, read from
            `FIRECRAWL_API_URL` if not set. Defaults to Firecrawl's cloud API.
    """

    api_key: str = ""
    mode: str = "scrape"
    params: Dict[str, Any] = {}
    timeout: Optional[int] = None
    api_url: Optional[str] = None

    model_config = SettingsConfigDict(env_prefix="FIRECRAWL_")


class ExaCrawlerConfig(BaseCrawlerConfig):
    api_key: str = ""

    model_config = SettingsConfigDict(env_prefix="EXA_")


class SpiderConfig(BaseCrawlerConfig):
    """Opt-in Spider Cloud settings; timeouts are in seconds.

    ``limit`` caps pages per seed URL in crawl mode. The default scrape mode
    loads only the supplied URLs. Explicit settings override SPIDER_* env vars.
    """

    api_key: str = Field(default="", repr=False)
    mode: Literal["scrape", "crawl"] = "scrape"
    limit: int = Field(default=1, gt=0)
    timeout: float = Field(default=60, gt=0, allow_inf_nan=False)

    model_config = SettingsConfigDict(env_prefix="SPIDER_")

    @field_validator("limit", mode="before")
    @classmethod
    def validate_limit(cls, value: Any) -> Any:
        """Accept integer settings and env strings, not booleans or floats."""
        if isinstance(value, (bool, float)):
            raise ValueError("Spider limit must be a positive integer")
        return value


class Crawl4aiConfig(BaseCrawlerConfig):
    """Configuration for the Crawl4aiCrawler."""

    crawl_mode: Literal["simple", "deep"] = "simple"
    extraction_strategy: Optional["ExtractionStrategy"] = None
    markdown_strategy: Optional["MarkdownGenerationStrategy"] = None
    deep_crawl_strategy: Optional["DeepCrawlStrategy"] = None
    scraping_strategy: Optional["ContentScrapingStrategy"] = None
    browser_config: Optional["BrowserConfig"] = None
    run_config: Optional["CrawlerRunConfig"] = None

    model_config = SettingsConfigDict(arbitrary_types_allowed=True)


# Resolve forward references for Crawl4aiConfig after the class is defined
try:
    from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
    from crawl4ai.content_scraping_strategy import ContentScrapingStrategy
    from crawl4ai.deep_crawling import DeepCrawlStrategy
    from crawl4ai.extraction_strategy import ExtractionStrategy
    from crawl4ai.markdown_generation_strategy import MarkdownGenerationStrategy

    # Rebuild the model with resolved references
    Crawl4aiConfig.model_rebuild()
except ImportError:
    # If crawl4ai is not installed, leave forward refs as strings
    pass


class BaseCrawler(ABC):
    """Abstract base class for web crawlers."""

    def __init__(self, config: BaseCrawlerConfig):
        """Initialize the base crawler.

        Args:
            config: Configuration for the crawler
        """
        self.parser = config.parser if self.needs_parser else None
        self.config: BaseCrawlerConfig = config

    @property
    @abstractmethod
    def needs_parser(self) -> bool:
        """Indicates whether the crawler requires a parser."""
        pass

    @abstractmethod
    def crawl(self, urls: List[str]) -> List[Document]:
        pass

    def _process_document(self, url: str) -> List[Document]:
        if self.parser:
            import requests
            from requests.structures import CaseInsensitiveDict

            if self._is_document_url(url):
                try:
                    doc_parser = DocumentParser.create(url, self.parser.config)
                    new_chunks = doc_parser.get_doc_chunks()
                    if not new_chunks:
                        # If the document is empty, try to extract images
                        img_parser = ImagePdfParser(url, self.parser.config)
                        new_chunks = img_parser.get_doc_chunks()
                    return new_chunks
                except Exception as e:
                    hint = _limit_hint(e, self.parser.config)
                    logging.error(f"Error parsing {url}: {e}{hint}")
                    return []

            else:
                config = self.parser.config
                try:
                    headers = requests.head(
                        url,
                        timeout=(
                            config.url_connect_timeout,
                            config.url_read_timeout,
                        ),
                    ).headers
                except Exception as e:
                    hint = _limit_hint(e, config)
                    logging.warning(f"Error getting headers for {url}: {e}{hint}")
                    headers = CaseInsensitiveDict()

                content_type = headers.get("Content-Type", "").lower()
                temp_file_suffix = None
                if "application/pdf" in content_type:
                    temp_file_suffix = ".pdf"
                elif (
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    in content_type
                ):
                    temp_file_suffix = ".docx"
                elif "application/msword" in content_type:
                    temp_file_suffix = ".doc"

                if temp_file_suffix:
                    try:
                        content, _ = fetch_configured_url(url, config)
                        with NamedTemporaryFile(
                            delete=False, suffix=temp_file_suffix
                        ) as temp_file:
                            temp_file.write(content)
                            temp_file_path = temp_file.name
                        doc_parser = DocumentParser.create(temp_file_path, config)
                        docs = doc_parser.get_doc_chunks()
                        os.remove(temp_file_path)
                        return docs
                    except Exception as e:
                        hint = _limit_hint(e, config)
                        logging.error(f"Error downloading/parsing {url}: {e}{hint}")
                        return []
        return []

    def _is_document_url(self, url: str) -> bool:
        return any(url.lower().endswith(ext) for ext in [".pdf", ".docx", ".doc"])


class CrawlerFactory:
    """Factory for creating web crawlers."""

    @staticmethod
    def create_crawler(config: BaseCrawlerConfig) -> BaseCrawler:
        """Create a crawler instance based on configuration type.

        Args:
            config: Configuration for the crawler

        Returns:
            A BaseCrawler instance

        Raises:
            ValueError: If config type is not supported
        """
        if isinstance(config, TrafilaturaConfig):
            return TrafilaturaCrawler(config)
        elif isinstance(config, FirecrawlConfig):
            return FirecrawlCrawler(config)
        elif isinstance(config, ExaCrawlerConfig):
            return ExaCrawler(config)
        elif isinstance(config, SpiderConfig):
            return SpiderCrawler(config)
        elif isinstance(config, Crawl4aiConfig):
            return Crawl4aiCrawler(config)
        else:
            raise ValueError(f"Unsupported crawler configuration type: {type(config)}")


class TrafilaturaCrawler(BaseCrawler):
    """Crawler implementation using Trafilatura."""

    def __init__(self, config: TrafilaturaConfig):
        """Initialize the Trafilatura crawler.

        Args:
            config: Configuration for the crawler
        """
        super().__init__(config)
        self.config: TrafilaturaConfig = config

    @property
    def needs_parser(self) -> bool:
        return True

    def crawl(self, urls: List[str]) -> List[Document]:
        import trafilatura
        from trafilatura.downloads import (
            add_to_compressed_dict,
            buffered_downloads,
            load_download_buffer,
        )

        docs = []
        dl_dict = add_to_compressed_dict(urls)

        while not dl_dict.done:
            buffer, dl_dict = load_download_buffer(dl_dict, sleep_time=5)
            for url, result in buffered_downloads(buffer, self.config.threads):
                parsed_doc = self._process_document(url)
                if parsed_doc:
                    docs.extend(parsed_doc)
                else:
                    text = trafilatura.extract(
                        result,
                        no_fallback=False,
                        favor_recall=True,
                        include_formatting=True,
                        output_format=self.config.format,
                        with_metadata=True,  # Title, date, author... at start of text
                    )
                    if text is not None and self.config.format in ["xml", "html"]:
                        # heading_style="ATX" for markdown headings, i.e. #, ##, etc.
                        # The `text is not None` guard is load-bearing twice
                        # over. markdownify types its first argument `str` as
                        # of 1.x (and raises TypeError on None in every
                        # version), while `trafilatura.extract` returns
                        # `str | None` -- it yields None for a page it cannot
                        # extract, e.g. one with only a <title>. Skipping the
                        # conversion leaves `text` None, so the raw-response
                        # fallback just below can do its job instead.
                        text = md.markdownify(text, heading_style="ATX")
                    if text is None and result is not None and isinstance(result, str):
                        text = result
                    if text:
                        docs.append(
                            Document(content=text, metadata=DocMetaData(source=url))
                        )

        return docs


def _snake_case_keys(params: Dict[str, Any]) -> Dict[str, Any]:
    """Convert camelCase keys (v1 Firecrawl API style) to snake_case.

    Top-level option names only. Names nested inside an option -- an entry
    of `actions`, a `formats` entry -- must already use their v2 spelling:
    a nested dict is as likely to be user data (a JSON extraction schema,
    a `headers` map) as a set of option names, and renaming keys there
    would corrupt the request.
    """
    return {
        re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", k).lower(): v for k, v in params.items()
    }


def _is_format_container(formats: Any) -> bool:
    """Whether `formats` is the SDK's set of format flags, not one format.

    A single format carries a `type` (`{"type": "json"}`, `JsonFormat`);
    the `ScrapeFormats` container instead has one boolean per format. The
    SDK accepts either, so both have to be recognised.
    """
    if isinstance(formats, BaseModel):
        return "type" not in type(formats).model_fields
    return isinstance(formats, dict) and "type" not in formats


def _with_markdown(formats: Any) -> Any:
    """Make sure `markdown` is among the requested Firecrawl formats."""
    if _is_format_container(formats):
        # flip markdown on in place of appending to a list of formats
        if isinstance(formats, BaseModel):
            return formats.model_copy(update={"markdown": True})
        return {**formats, "markdown": True}
    if isinstance(formats, (str, dict, BaseModel)):
        # a single format, not an iterable of them: pydantic models iterate
        # as (field, value) pairs, so wrapping has to come first
        formats = [formats]
    formats = list(formats or [])
    has_markdown = any(
        f == "markdown" or (isinstance(f, dict) and f.get("type") == "markdown")
        # a format model, e.g. Format(type="markdown"), which would
        # otherwise be sent alongside a duplicate bare "markdown"
        or getattr(f, "type", None) == "markdown"
        for f in formats
    )
    return formats if has_markdown else ["markdown", *formats]


class FirecrawlCrawler(BaseCrawler):
    """Crawler implementation using Firecrawl."""

    def __init__(self, config: FirecrawlConfig) -> None:
        """Initialize the Firecrawl crawler.

        Args:
            config: Configuration for the crawler
        """
        super().__init__(config)
        self.config: FirecrawlConfig = config

    @property
    def needs_parser(self) -> bool:
        return False

    def _return_save_incremental_results(
        self, app: "Firecrawl", crawl_id: str, output_dir: str = "firecrawl_output"
    ) -> List[Document]:
        # Code used verbatim from firecrawl blog with few modifications
        # https://www.firecrawl.dev/blog/mastering-the-crawl-endpoint-in-firecrawl
        import json
        import time
        from pathlib import Path

        from tqdm import tqdm

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        processed_urls: set[str] = set()
        docs = []

        with tqdm(desc="Pages saved", unit=" pages", dynamic_ncols=True) as pbar:
            while True:
                # Check current status
                status = app.get_crawl_status(crawl_id)
                new_pages = 0

                # Save new pages
                for page in status.data:
                    metadata = page.metadata
                    url = (metadata.url or metadata.source_url) if metadata else None
                    if not url:
                        # a page with no metadata, or none naming its URL,
                        # used to raise KeyError here; report it rather than
                        # turning that crash into a silent drop
                        logging.warning(
                            "Firecrawl returned a crawled page with no URL in "
                            "its metadata. Skipping but continuing."
                        )
                        continue
                    if url not in processed_urls:
                        content = page.markdown or ""
                        if not content:
                            # same filter scrape mode applies; left
                            # unprocessed so a later poll can still pick it
                            # up if the content arrives
                            logging.warning(
                                f"Firecrawl returned no markdown for {url}. "
                                "Skipping but continuing."
                            )
                            continue
                        filename = f"{output_dir}/{len(processed_urls)}.md"
                        with open(filename, "w") as f:
                            f.write(content)
                        docs.append(
                            Document(
                                content=content,
                                metadata=DocMetaData(
                                    source=url,
                                    title=metadata.title or "Unknown Title",
                                ),
                            )
                        )
                        processed_urls.add(url)
                        new_pages += 1
                pbar.update(new_pages)  # Update progress bar with new pages

                if status.status in ("completed", "failed", "cancelled"):
                    break
                time.sleep(5)  # Wait before checking again

        if status.status == "completed":
            print(f"Saved {len(processed_urls)} pages.")
        else:
            logging.warning(
                f"Firecrawl crawl {crawl_id} ended with status "
                f"'{status.status}'; returning the {len(docs)} pages saved."
            )
        with open(f"{output_dir}/full_results.json", "w") as f:
            json.dump(status.model_dump(mode="json"), f, indent=2)
        return docs

    @staticmethod
    def _check_options(params: Dict[str, Any], method: Any, name: str) -> None:
        """Reject options the Firecrawl SDK method does not accept."""
        # url is positional; alexandria / request_id change what scrape returns.
        # Neither method takes **kwargs as of 4.x, which the extra is pinned to;
        # if one ever did, "kwargs" would land in `allowed` and a passthrough
        # option would still be rejected -- failing closed, not open.
        allowed = set(inspect.signature(method).parameters) - {
            "url",
            "alexandria",
            "request_id",
        }
        unknown = set(params) - allowed
        if unknown:
            raise ValueError(
                f"Unsupported Firecrawl {name} option(s): {sorted(unknown)}"
            )

    def crawl(self, urls: List[str]) -> List[Document]:
        try:
            from firecrawl import Firecrawl
        except ImportError:
            raise LangroidImportError("firecrawl", "firecrawl")

        # The SDK exports no public alias for these, so the private paths are
        # the only way in. They stay outside the LangroidImportError above: if
        # 4.x moves them, the user should see the real ImportError and not be
        # told to install a package they already have.
        from firecrawl.v2.types import CrawlRequest, ScrapeOptions
        from firecrawl.v2.utils.error_handler import (
            PaymentRequiredError,
            UnauthorizedError,
        )

        client_kwargs: Dict[str, Any] = {"origin": "langroid"}
        if self.config.api_url:
            client_kwargs["api_url"] = self.config.api_url
        app = Firecrawl(api_key=self.config.api_key or None, **client_kwargs)
        docs = []
        params = _snake_case_keys(self.config.params)

        if self.config.timeout is not None:
            params["timeout"] = self.config.timeout  # Add/override timeout in params

        if self.config.mode == "scrape":
            self._check_options(params, app.scrape, "scrape")
            formats = _with_markdown(params.pop("formats", None))
            for url in urls:
                try:
                    result = app.scrape(url, formats=formats, **params)
                except (UnauthorizedError, PaymentRequiredError):
                    # a bad key or no credits fails every URL: raise it
                    raise
                except Exception as e:
                    logging.warning(
                        f"Firecrawl encountered an error for {url}: {e}. "
                        "Skipping but continuing."
                    )
                    continue
                metadata = result.metadata
                status_code = metadata.status_code if metadata else None
                if metadata is None or status_code != 200:
                    logging.warning(
                        f"Firecrawl returned status {status_code} for {url}. "
                        "Skipping but continuing."
                    )
                    continue
                content = result.markdown or ""
                if not content:
                    # a 200 with no markdown used to raise KeyError and be
                    # skipped; don't let blank docs through to the parser
                    logging.warning(
                        f"Firecrawl returned no markdown for {url}. "
                        "Skipping but continuing."
                    )
                    continue
                docs.append(
                    Document(
                        content=content,
                        metadata=DocMetaData(
                            source=url,
                            title=metadata.title or "Unknown Title",
                        ),
                    )
                )
        elif self.config.mode == "crawl":
            if not isinstance(urls, list) or len(urls) != 1:
                raise ValueError(
                    "Crawl mode expects 'urls' to be a list containing a single URL."
                )

            options = params.pop("scrape_options", None) or {}
            if isinstance(options, ScrapeOptions):
                # not exclude_unset: `type` is defaulted rather than set on
                # every format model, and Dict[str, Any] is the first member
                # of the formats union, so dropping it leaves a typeless dict
                # that is absorbed as-is instead of coerced back into the
                # model -- silently untyping a JSON extraction request. Every
                # ScrapeOptions field defaults to None, so at the top level
                # this omits exactly what exclude_unset did.
                options = options.model_dump(exclude_none=True)
            options = _snake_case_keys(options)
            # start_crawl ignores flat scrape options (timeout, formats, ...)
            # once scrape_options is set, so move them in here -- except the
            # ones CrawlRequest also takes at the top level, which the SDK
            # reads only from there for a crawl (`integration`, as of 4.x).
            page_only = set(ScrapeOptions.model_fields) - set(CrawlRequest.model_fields)
            for key in list(params):
                if key in page_only:
                    options.setdefault(key, params.pop(key))
            if self.config.timeout is not None:
                options["timeout"] = self.config.timeout
            options["formats"] = _with_markdown(options.get("formats"))
            # ScrapeOptions does not forbid extras, so an unknown key here
            # would be dropped silently rather than reported
            unknown = set(options) - set(ScrapeOptions.model_fields)
            if unknown:
                raise ValueError(
                    f"Unsupported Firecrawl scrape_options: {sorted(unknown)}"
                )
            self._check_options(params, app.start_crawl, "crawl")
            scrape_options = ScrapeOptions(**options)

            # Start the crawl
            job = app.start_crawl(urls[0], scrape_options=scrape_options, **params)

            # Save results incrementally
            docs = self._return_save_incremental_results(app, job.id)
        return docs


class SpiderCrawler(BaseCrawler):
    """Load Markdown from Spider Cloud using synchronous JSON responses."""

    def __init__(self, config: SpiderConfig) -> None:
        super().__init__(config)
        self.config: SpiderConfig = config

    @property
    def needs_parser(self) -> bool:
        return True

    def crawl(self, urls: List[str]) -> List[Document]:
        """Load pages, retaining successful results when another page fails.

        Args:
            urls: Page URLs, or seed URLs when mode is ``crawl``.

        Returns:
            Unchunked web documents and any locally parsed document chunks.

        Raises:
            ValueError: If a nonempty load has no Spider API key.
        """
        import requests

        if not urls:
            return []
        if not self.config.api_key.strip():
            raise ValueError("SPIDER_API_KEY is required in your env or .env")

        docs: List[Document] = []
        for index, url in enumerate(urls):
            if self._is_document_url(url):
                document_docs = self._process_document(url)
                if not document_docs:
                    # There is deliberately no Spider fallback here, so say so
                    # rather than dropping the URL without a trace.
                    logging.warning(
                        "Spider request %d: document URL yielded no content; "
                        "skipping (document URLs are not sent to Spider).",
                        index,
                    )
                docs.extend(document_docs)
                continue

            payload: Dict[str, Any] = {"url": url, "return_format": "markdown"}
            if self.config.mode == "crawl":
                payload["limit"] = self.config.limit
            try:
                response = requests.post(
                    f"https://api.spider.cloud/{self.config.mode}",
                    headers={
                        "Authorization": f"Bearer {self.config.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.config.timeout,
                )
                response.raise_for_status()
                pages = response.json()
            except (requests.RequestException, ValueError) as error:
                # Servers and exceptions may echo credentials or response data,
                # so log only the error type and the numeric HTTP status, which
                # is what distinguishes a bad key (401) from throttling (429).
                status = getattr(getattr(error, "response", None), "status_code", None)
                logging.warning(
                    "Spider request %d failed (%s%s); skipping.",
                    index,
                    type(error).__name__,
                    f", HTTP {status}" if isinstance(status, int) else "",
                )
                continue

            if not isinstance(pages, list):
                logging.warning("Spider request %d returned invalid JSON shape.", index)
                continue
            if not pages:
                # Not an error, but the caller sees only an empty list, so leave
                # a trace of which request came back with nothing.
                logging.info("Spider request %d returned no pages.", index)
            for page_index, page in enumerate(pages):
                doc = self._page_to_document(page, url, index, page_index)
                if doc is not None:
                    docs.append(doc)
        return docs

    def _page_to_document(
        self, page: Any, url: str, request_index: int, page_index: int
    ) -> Optional[Document]:
        """Validate a page without logging untrusted response values."""
        if not isinstance(page, dict):
            reason = "invalid page shape"
        elif (
            not isinstance(page.get("status"), int)
            or not 200 <= page["status"] < 300
            or page.get("error")
        ):
            reason = "failed or invalid page status"
        elif not isinstance(page.get("content"), str):
            reason = "invalid content"
        elif not page["content"].strip():
            # A blank page is a normal crawl outcome, not a fault, but it still
            # has to be visible: otherwise an all-blank crawl logs nothing.
            logging.info(
                "Spider request %d page %d: blank content; skipping.",
                request_index,
                page_index,
            )
            return None
        else:
            source = page.get("url")
            if self.config.mode == "scrape" and (source is None or source == ""):
                source = url
            if isinstance(source, str) and source.strip():
                return Document(
                    content=page["content"], metadata=DocMetaData(source=source)
                )
            reason = "missing or invalid page URL"
        logging.warning(
            "Spider request %d page %d: %s; skipping.",
            request_index,
            page_index,
            reason,
        )
        return None


class ExaCrawler(BaseCrawler):
    """Crawler implementation using Exa API."""

    def __init__(self, config: ExaCrawlerConfig) -> None:
        """Initialize the Exa crawler.

        Args:
            config: Configuration for the crawler
        """
        super().__init__(config)
        self.config: ExaCrawlerConfig = config

    @property
    def needs_parser(self) -> bool:
        return True

    def crawl(self, urls: List[str]) -> List[Document]:
        """Crawl the given URLs using Exa SDK.

        Args:
            urls: List of URLs to crawl

        Returns:
            List of Documents with content extracted from the URLs

        Raises:
            LangroidImportError: If the exa package is not installed
            ValueError: If the Exa API key is not set
        """
        try:
            from exa_py import Exa
        except ImportError:
            raise LangroidImportError("exa", "exa")

        if not self.config.api_key:
            raise ValueError("EXA_API_KEY key is required in your env or .env")

        exa = Exa(self.config.api_key)
        docs = []

        try:
            for url in urls:
                parsed_doc_chunks = self._process_document(url)
                if parsed_doc_chunks:
                    docs.extend(parsed_doc_chunks)
                    continue
                else:
                    results = exa.get_contents(
                        [url],
                        livecrawl="always",
                        text={
                            "include_html_tags": True,
                        },
                    )
                    result = results.results[0]
                    if result.text:
                        md_text = md.markdownify(result.text, heading_style="ATX")
                        # append a NON-chunked document
                        # (metadata.is_chunk = False, so will be chunked downstream)
                        docs.append(
                            Document(
                                content=md_text,
                                metadata=DocMetaData(
                                    source=url,
                                    title=getattr(result, "title", "Unknown Title"),
                                    published_date=getattr(
                                        result, "published_date", "Unknown Date"
                                    ),
                                ),
                            )
                        )

        except Exception as e:
            logging.error(f"Error retrieving content from Exa API: {e}")

        return docs


class Crawl4aiCrawler(BaseCrawler):
    """
    Crawler implementation using the crawl4ai library.

    This crawler intelligently dispatches URLs. Standard web pages are rendered
    and scraped using the crawl4ai browser engine. Direct links to documents
    (PDF, DOCX, etc.) are delegated to the framework's internal DocumentParser.
    """

    def __init__(self, config: Crawl4aiConfig) -> None:
        """Initialize the Crawl4ai crawler."""
        super().__init__(config)
        self.config: Crawl4aiConfig = config

    @property
    def needs_parser(self) -> bool:
        """
        Indicates that this crawler relies on the framework's DocumentParser
        for handling specific file types like PDF, DOCX, etc., which
        the browser engine cannot parse directly.
        """
        return True

    def crawl(self, urls: List[str]) -> List[Document]:
        """
        Executes the crawl by separating document URLs from web page URLs.

        - Document URLs (.pdf, .docx, etc.) are processed using `_process_document`.
        - Web page URLs are handled using the async crawl4ai engine.
        """
        all_documents: List[Document] = []
        webpage_urls: List[str] = []

        # Step 1: Separate URLs into documents and web pages
        for url in urls:
            parsed_doc_chunks = self._process_document(url)
            if parsed_doc_chunks:
                all_documents.extend(parsed_doc_chunks)
            else:
                webpage_urls.append(url)

        # Step 2: Process web page URLs asynchronously
        if webpage_urls:
            try:
                loop = asyncio.get_running_loop()
                if loop.is_running():
                    import nest_asyncio

                    nest_asyncio.apply()
                web_docs = asyncio.run(self._async_crawl(webpage_urls))
            except RuntimeError:
                web_docs = asyncio.run(self._async_crawl(webpage_urls))

            all_documents.extend(web_docs)

        return all_documents

    def _translate_result_to_document(
        self, result: "CrawlResult"
    ) -> Optional[Document]:
        """Converts a crawl4ai CrawlResult into the framework's Document format."""
        if not result.success:
            logging.warning(
                f"Crawl4ai failed for URL {result.url}: {result.error_message}"
            )
            return None

        content = ""
        if result.extracted_content:
            content = result.extracted_content
        elif result.markdown:
            if (
                hasattr(result.markdown, "fit_markdown")
                and result.markdown.fit_markdown
            ):
                content = result.markdown.fit_markdown
            elif hasattr(result.markdown, "raw_markdown"):
                content = result.markdown.raw_markdown
            else:
                content = str(result.markdown)

        if not content:
            logging.warning(f"Crawl4ai returned no content for URL {result.url}")
            return None

        # Extract metadata safely
        title = "Unknown Title"
        published_date = "Unknown Date"

        if result.metadata:
            title = result.metadata.get("title", "Unknown Title")
            # Try common date field names
            for date_field in [
                "published_date",
                "datePublished",
                "article:published_time",
                "pubdate",
            ]:
                if date_field in result.metadata:
                    published_date = result.metadata.get(date_field)
                    break

        meta = DocMetaData(
            source=result.url,
            title=title,
            published_date=published_date,
            # Note: source_content is meant for reference content, not metadata
            # Keeping it minimal as other crawlers don't populate it
        )
        return Document(content=content, metadata=meta)

    async def _async_crawl(self, urls: List[str]) -> List[Document]:
        try:
            from crawl4ai import AsyncWebCrawler

            # Import configs here for lazy loading
            from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
        except ImportError:
            raise LangroidImportError(
                "crawl4ai", "pip install 'crawl4ai[all]' or 'crawl4ai'"
            )

        # CHANGE 2: Handle the new optional config fields.
        # Use the user-provided config if it exists, otherwise create a default one.
        browser_config = self.config.browser_config or BrowserConfig()
        run_config = self.config.run_config or CrawlerRunConfig()

        if self.config.extraction_strategy:
            run_config.extraction_strategy = self.config.extraction_strategy
        if self.config.markdown_strategy:
            run_config.markdown_generator = self.config.markdown_strategy
        if self.config.deep_crawl_strategy:
            run_config.deep_crawl_strategy = self.config.deep_crawl_strategy
        if self.config.scraping_strategy:
            run_config.scraping_strategy = self.config.scraping_strategy

        crawled_documents: List[Document] = []

        async with AsyncWebCrawler(config=browser_config) as crawler:
            if self.config.crawl_mode == "simple":
                for url in urls:
                    result = await crawler.arun(url, config=run_config)
                    doc = self._translate_result_to_document(result)
                    if doc:
                        crawled_documents.append(doc)

            elif self.config.crawl_mode == "deep":
                if not urls:
                    return []
                if not run_config.deep_crawl_strategy:
                    logging.warning(
                        "Deep crawl mode requires a deep_crawl_strategy in the config."
                    )
                    return []

                # In deep crawl mode, `crawl4ai` will discover and crawl pages
                # starting from the seed URL. It will not process direct document links
                # found during the deep crawl; it is designed to follow hyperlinks.
                crawl_results = await crawler.arun(urls[0], config=run_config)

                if isinstance(crawl_results, list):
                    for result in crawl_results:
                        doc = self._translate_result_to_document(result)
                        if doc:
                            crawled_documents.append(doc)
                else:
                    async for result in crawl_results:
                        doc = self._translate_result_to_document(result)
                        if doc:
                            crawled_documents.append(doc)

        return crawled_documents


class URLLoader:
    """Loads URLs and extracts text using a specified crawler."""

    def __init__(
        self,
        urls: List[Any],
        parsing_config: ParsingConfig = ParsingConfig(),
        crawler_config: Optional[BaseCrawlerConfig] = None,
    ):
        """Initialize the URL loader.

        Args:
            urls: List of URLs to load
            parsing_config: Configuration for parsing
            crawler_config: Configuration for the crawler
        """
        self.urls = urls
        self.parsing_config = parsing_config

        if crawler_config is None:
            crawler_config = TrafilaturaConfig(parser=Parser(parsing_config))

        self.crawler = CrawlerFactory.create_crawler(crawler_config)
        if self.crawler.needs_parser:
            self.crawler.parser = Parser(parsing_config)

    def load(self) -> List[Document]:
        """Load the URLs using the specified crawler."""
        return self.crawler.crawl(self.urls)
