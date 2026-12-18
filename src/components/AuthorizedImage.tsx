import { useEffect, useState } from 'react';
import { ImageOff } from 'lucide-react';
import { apiClient } from '../services/apiClient';

interface AuthorizedImageProps {
  src: string | null | undefined;
  alt: string;
  className?: string;
}

export function AuthorizedImage({ src, alt, className = '' }: AuthorizedImageProps) {
  const [objectUrl, setObjectUrl] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let createdUrl: string | null = null;
    setObjectUrl(null);
    setFailed(false);

    if (!src) return undefined;

    apiClient
      .fetchArtifactBlobUrl(src)
      .then((blobUrl) => {
        if (cancelled) {
          URL.revokeObjectURL(blobUrl);
          return;
        }
        createdUrl = blobUrl;
        setObjectUrl(blobUrl);
      })
      .catch(() => {
        if (!cancelled) {
          setFailed(true);
        }
      });

    return () => {
      cancelled = true;
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl);
      }
    };
  }, [src]);

  if (!src || failed) {
    return (
      <div className="flex flex-col items-center justify-center gap-1.5 text-slate-400 p-4 text-center">
        <ImageOff className="w-5 h-5" aria-hidden="true" />
        <span className="text-xs">Preview unavailable</span>
      </div>
    );
  }

  if (!objectUrl) {
    return (
      <div className="w-full h-32 rounded-lg bg-slate-100 animate-pulse" aria-label={`Loading ${alt}`} />
    );
  }

  return (
    <img
      src={objectUrl}
      alt={alt}
      referrerPolicy="no-referrer"
      className={className}
    />
  );
}
