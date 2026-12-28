import re
import json
from typing import List, Tuple, Optional
from ice.skills.whatsapp.models import ContactCandidate, ConfidenceBand
from ice.skills.whatsapp.state.repositories import ContactRepo

class ContactResolver:
    def __init__(self, repo: ContactRepo, weights: Optional[dict] = None):
        self.repo = repo
        self.weights = weights or {
            'exact_name': 1.0,
            'normalized_name': 0.8,
            'alias': 0.6,
            'phone': 1.0,
            'recent_chat': 0.3,
            'context': 0.2,
            'group_context': 0.15
        }

    def _normalize(self, text: str) -> str:
        if not text:
            return ""
        return re.sub(r'[^a-z0-9]', '', text.lower())

    def _score_candidate(self, candidate: ContactCandidate, target: str) -> float:
        score = 0.0
        norm_target = self._normalize(target)
        norm_name = self._normalize(candidate.display_name)
        
        if target.lower() == (candidate.display_name or "").lower():
            score += self.weights['exact_name']
        elif norm_target == norm_name:
            score += self.weights['normalized_name']
            
        if candidate.aliases and target in candidate.aliases:
            score += self.weights['alias']
            
        if target == candidate.phone:
            score += self.weights['phone']
            
        return score

    def resolve(self, target: str) -> Tuple[List[ContactCandidate], ConfidenceBand]:
        all_contacts_dicts = self.repo.get_all()
        candidates_scores = []
        
        if not all_contacts_dicts:
            synthetic = ContactCandidate(
                jid=target,
                display_name=target,
                normalized_name=self._normalize(target),
                phone=None,
                aliases=None,
                is_group=False
            )
            return [synthetic], ConfidenceBand.HIGH

        for contact_dict in all_contacts_dicts:
            aliases = contact_dict.get('aliases')
            if isinstance(aliases, str):
                try:
                    aliases = json.loads(aliases)
                except:
                    aliases = None
                    
            candidate = ContactCandidate(
                jid=contact_dict.get('jid', ''),
                display_name=contact_dict.get('display_name', ''),
                normalized_name=contact_dict.get('normalized_name', ''),
                phone=contact_dict.get('phone'),
                aliases=aliases,
                is_group=bool(contact_dict.get('is_group', False))
            )
            score = self._score_candidate(candidate, target)
            if score > 0:
                candidates_scores.append((candidate, score))
                
        candidates_scores.sort(key=lambda x: x[1], reverse=True)
        
        # When no candidates match, or when top score < 0.6, return synthetic fallback with LOW confidence
        if not candidates_scores or candidates_scores[0][1] < 0.6:
            synthetic = ContactCandidate(
                jid=target,
                display_name=target,
                normalized_name=self._normalize(target),
                phone=None,
                aliases=None,
                is_group=False
            )
            return [synthetic], ConfidenceBand.LOW
            
        top_score = candidates_scores[0][1]
        
        if top_score >= 1.0:
            band = ConfidenceBand.HIGH
        else:
            band = ConfidenceBand.MEDIUM
            
        return [c for c, s in candidates_scores if s >= 0.6], band
