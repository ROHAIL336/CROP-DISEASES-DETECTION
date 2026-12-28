(() => {
  "use strict";

  const cache = new Map();

  function extractSearchQuery(diseaseName, pathogen, wikiQuery) {
    if (wikiQuery && !wikiQuery.toLowerCase().includes("cultivation")) {
      return wikiQuery.trim();
    }
    if (diseaseName) {
      const parts = diseaseName.split(/[—–-]/);
      const diseasePart = (parts.length > 1 ? parts[parts.length - 1] : diseaseName)
        .replace(/\(.*?\)/g, "")
        .trim();
      if (diseasePart && diseasePart.toLowerCase() !== "healthy" && diseasePart.toLowerCase() !== "healthy leaf") {
        return diseasePart;
      }
    }
    if (pathogen) {
      const match = pathogen.match(/\(([^)]+)\)/);
      if (match && match[1]) return match[1].split("/")[0].trim();
    }
    return (diseaseName || "Plant disease").replace(/\(.*?\)/g, "").trim();
  }

  function extractScientificGenus(pathogen) {
    if (!pathogen) return null;
    const match = pathogen.match(/\(([A-Z][a-z]+(?:\s+[a-z]+)?)/);
    if (!match) return null;
    const name = match[1].trim();
    if (/^(No |Abiotic|Plant |Sucking|Fungal|Bacterial|Insect|Arachnid|Soilborne)/i.test(name)) {
      return null;
    }
    return name;
  }

  function buildPortalLinks(query, cropName) {
    const fullQ = cropName ? `${cropName.split("(")[0].trim()} ${query}` : query;
    const encFull = encodeURIComponent(fullQ);
    const encQ = encodeURIComponent(query);
    return [
      {
        name: "PlantVillage (Penn State)",
        url: `https://plantvillage.psu.edu/search?q=${encFull}`,
        tag: "Disease Guide",
      },
      {
        name: "CABI PlantwisePlus",
        url: `https://plantwiseplusknowledgebank.org/action/doSearch?AllField=${encFull}`,
        tag: "Pathology DB",
      },
      {
        name: "FAO Agriculture",
        url: `https://www.fao.org/search/en/?q=${encFull}`,
        tag: "UN FAO",
      },
      {
        name: "UC IPM Extension",
        url: `https://ipm.ucanr.edu/search/?q=${encQ}`,
        tag: "IPM Treatment",
      },
      {
        name: "PARC Pakistan",
        url: `https://www.google.com/search?q=${encodeURIComponent(`site:parc.gov.pk ${fullQ}`)}`,
        tag: "Pakistan Agri",
      },
    ];
  }

  async function fetchWithTimeout(url, timeoutMs = 7000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(url, { signal: controller.signal });
      if (!res.ok) return null;
      return await res.json();
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  async function fetchWikipediaSummary(query) {
    // 1. Search Wikipedia for the closest plant pathology article
    const searchUrl =
      `https://en.wikipedia.org/w/api.php?action=query&list=search` +
      `&srsearch=${encodeURIComponent(`${query} plant disease`)}` +
      `&srlimit=2&format=json&origin=*`;
    const searchData = await fetchWithTimeout(searchUrl);
    let title = searchData?.query?.search?.[0]?.title;

    if (!title) {
      const fallbackSearchUrl =
        `https://en.wikipedia.org/w/api.php?action=query&list=search` +
        `&srsearch=${encodeURIComponent(query)}` +
        `&srlimit=1&format=json&origin=*`;
      const fbData = await fetchWithTimeout(fallbackSearchUrl);
      title = fbData?.query?.search?.[0]?.title;
    }
    if (!title) return null;

    const summaryUrl = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title)}`;
    const summary = await fetchWithTimeout(summaryUrl);
    if (!summary || !summary.extract) return null;

    return {
      title: summary.title || title,
      description: summary.description || "",
      extract: summary.extract,
      url: summary.content_urls?.desktop?.page || `https://en.wikipedia.org/wiki/${encodeURIComponent(title)}`,
      thumbnail: summary.thumbnail?.source || null,
    };
  }

  async function fetchOpenAlexPapers(query, cropName) {
    const cleanCrop = (cropName || "").split("(")[0].trim();
    const q = cleanCrop && cleanCrop.toLowerCase() !== "general leaf"
      ? `${cleanCrop} ${query} leaf disease`
      : `${query} plant disease management`;
    const url =
      `https://api.openalex.org/works?search=${encodeURIComponent(q)}` +
      `&per-page=3&sort=cited_by_count:desc&select=id,display_name,publication_year,cited_by_count,doi,primary_location`;
    const data = await fetchWithTimeout(url);
    if (!data?.results?.length) return [];

    return data.results.map((work) => ({
      title: work.display_name || "Agricultural Research Article",
      year: work.publication_year || "",
      citations: work.cited_by_count || 0,
      url:
        work.primary_location?.landing_page_url ||
        work.doi ||
        work.id ||
        `https://openalex.org/works`,
    }));
  }

  async function fetchGbifTaxonomy(pathogen) {
    const sciName = extractScientificGenus(pathogen);
    if (!sciName) return null;
    const url = `https://api.gbif.org/v1/species/match?name=${encodeURIComponent(sciName)}`;
    const data = await fetchWithTimeout(url);
    if (!data || data.matchType === "NONE" || !data.usageKey) return null;
    return {
      scientificName: data.scientificName || sciName,
      kingdom: data.kingdom || "",
      phylum: data.phylum || "",
      family: data.family || "",
      rank: data.rank || "",
      url: `https://www.gbif.org/species/${data.usageKey}`,
    };
  }

  async function fetchOnlineResources({ diseaseName, cropName, pathogen, wikiQuery }) {
    const query = extractSearchQuery(diseaseName, pathogen, wikiQuery);
    const cacheKey = `${query}|${cropName || ""}|${pathogen || ""}`.toLowerCase();
    if (cache.has(cacheKey)) {
      return cache.get(cacheKey);
    }

    const portals = buildPortalLinks(query, cropName);

    const [wikipedia, papers, taxonomy] = await Promise.all([
      fetchWikipediaSummary(query),
      fetchOpenAlexPapers(query, cropName),
      fetchGbifTaxonomy(pathogen),
    ]);

    const result = {
      query,
      fetchedAt: new Date().toISOString(),
      onlineAvailable: Boolean(wikipedia || papers.length || taxonomy),
      wikipedia,
      papers,
      taxonomy,
      portals,
    };

    cache.set(cacheKey, result);
    return result;
  }

  window.OnlineDiseaseResources = {
    fetchOnlineResources,
    buildPortalLinks,
  };
})();
