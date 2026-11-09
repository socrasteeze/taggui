"""
Tests for the string helpers in `auto_captioning.tag_utils`: the comparison
key, duplicate removal, the keep list and two-tagger agreement.
"""
import pytest

from auto_captioning.tag_utils import (dedupe_tags, read_keep_list,
                                       select_tags, tag_key)


class TestTagKey:
    @pytest.mark.parametrize('tag', ['long_hair', 'Long Hair', ' long  hair '])
    def test_case_underscores_and_spacing_are_ignored(self, tag):
        assert tag_key(tag) == 'long hair'

    def test_kaomoji_keep_their_underscores(self):
        assert tag_key('^_^') == '^_^'

    def test_an_alias_resolves_to_its_canonical_tag(self):
        aliases = {'smiling': 'smile', 'very_long_hair': 'long_hair'}

        def resolve(text):
            return aliases.get(text, text)

        assert tag_key('Smiling', resolve) == 'smile'
        # Tag lists spell names with underscores, tags in captions do not.
        assert tag_key('very long hair', resolve) == 'long hair'
        assert tag_key('standing', resolve) == 'standing'


class TestDedupeTags:
    def test_the_first_spelling_is_kept(self):
        assert dedupe_tags(['long_hair', 'smile', 'Long Hair',
                            'long  hair']) == ['long_hair', 'smile']

    def test_aliases_merge_only_with_a_resolver(self):
        tags = ['smile', 'smiling']
        assert dedupe_tags(tags) == tags
        assert dedupe_tags(
            tags, lambda text: 'smile' if text == 'smiling' else text
        ) == ['smile']


class TestKeepList:
    def test_no_path_means_no_filtering(self):
        assert read_keep_list('  ') is None

    def test_tags_are_read_one_per_line_as_keys(self, tmp_path):
        path = tmp_path / 'keep.txt'
        path.write_text('From_Side\n\n  upper body \n', encoding='utf-8')
        assert read_keep_list(str(path)) == {'from side', 'upper body'}

    def test_a_missing_file_raises(self, tmp_path):
        with pytest.raises(OSError):
            read_keep_list(str(tmp_path / 'missing.txt'))


class TestSelectTags:
    RESULT = (('standing', 'from side', 'smile', 'long hair'),
              (0.9, 0.8, 0.7, 0.6))

    def test_without_filters_only_the_limit_applies(self):
        assert select_tags(self.RESULT, max_tags=2) == (
            ('standing', 'from side'), (0.9, 0.8))

    def test_only_tags_the_second_tagger_agrees_on_are_kept(self):
        other = (('Long_Hair', 'from side', 'sitting'), (0.9, 0.5, 0.4))
        assert select_tags(self.RESULT, other) == (
            ('from side', 'long hair'), (0.8, 0.6))

    def test_the_keep_list_narrows_the_result(self):
        assert select_tags(self.RESULT, keep={'standing', 'from side'}) == (
            ('standing', 'from side'), (0.9, 0.8))

    def test_the_limit_is_applied_after_the_filters(self):
        other = (('smile', 'long hair'), (0.9, 0.9))
        assert select_tags(self.RESULT, other, max_tags=1) == (
            ('smile',), (0.7,))

    def test_nothing_left_yields_no_tags(self):
        assert select_tags(self.RESULT, ((), ())) == ((), ())
