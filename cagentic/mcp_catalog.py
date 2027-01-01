"""The services that can be connected with one click, and where each one's MCP server is.

Every address here is the service's own. They all let a person sign in on their own page (see
`mcp_auth`), so there is no key to find, no program to install and no block to paste.

What isn't here, because it would be a button that can't work: Google Drive, Gmail, Slack and Figma
let in only programs that somebody has registered with them or that they have approved. A server of
theirs can still be added by hand.

GitHub is the other way round. Its own MCP server wants a registered program as well, but Cagentic
has tools of its own for it, and most people who use Git are signed in on this computer already
(`github.account_here`).
"""

from __future__ import annotations

from typing import NamedTuple
from urllib.parse import urlsplit


class Service(NamedTuple):
    id: str
    name: str
    url: str
    about: str  # what one can do with it, in a few words
    words: str = ""  # what else somebody may search for


SERVICES: tuple[Service, ...] = (
    Service("notion", "Notion", "https://mcp.notion.com/mcp", "Find, read and write your pages."),
    Service("github", "GitHub", "", "Look through repositories, issues and pull requests.", "git"),
    Service("linear", "Linear", "https://mcp.linear.app/mcp", "Find, create and update issues."),
    Service("todoist", "Todoist", "https://ai.todoist.net/mcp", "Add and tick off tasks.", "todo"),
    Service("vercel", "Vercel", "https://mcp.vercel.com", "Look at projects and deployments."),
    Service("supabase", "Supabase", "https://mcp.supabase.com/mcp", "Work with your databases."),
    Service("sentry", "Sentry", "https://mcp.sentry.dev/mcp", "Look into errors in your apps."),
    Service("canva", "Canva", "https://mcp.canva.com/mcp", "Find and create designs."),
    Service("airtable", "Airtable", "https://mcp.airtable.com/mcp", "Read and change your bases."),
    Service(
        "atlassian",
        "Jira and Confluence",
        "https://mcp.atlassian.com/v1/mcp",
        "Work with issues and pages.",
        "atlassian",
    ),
    Service("monday", "monday.com", "https://mcp.monday.com/mcp", "Work with your boards."),
    Service("miro", "Miro", "https://mcp.miro.com", "Read and add to your boards."),
    Service("stripe", "Stripe", "https://mcp.stripe.com", "Look up payments and customers."),
    Service("cloudflare", "Cloudflare", "https://bindings.mcp.cloudflare.com/mcp", "Work with Workers and storage."),
    Service("netlify", "Netlify", "https://netlify-mcp.netlify.app/mcp", "Look at sites and deploys."),
    Service("huggingface", "Hugging Face", "https://huggingface.co/mcp", "Search models, datasets and papers."),
)  # fmt: skip


def _plain(name: str) -> str:
    return "".join(letter for letter in name.lower() if letter.isalnum())


def find(name: str) -> Service | None:
    """The service a person or a model means by *name*."""
    asked = _plain(name)
    for one in SERVICES:
        if asked and asked in (one.id, _plain(one.name), *map(_plain, one.words.split())):
            return one
    return next((one for one in SERVICES if asked and asked in map(_plain, one.name.split())), None)


def _at(url: str) -> tuple[str, str, str]:
    at = urlsplit(url)
    return at.scheme.lower(), at.netloc.lower(), at.path.rstrip("/")


def of_address(url: str) -> Service | None:
    """The service whose own address *url* is, whatever somebody has called it."""
    return next((one for one in SERVICES if one.url and _at(one.url) == _at(url)), None)


def named(name: str) -> str:
    """How a service is written for a person: "Notion" for notion, and any other as it stands."""
    return next((one.name for one in SERVICES if one.id == name.lower()), name)
